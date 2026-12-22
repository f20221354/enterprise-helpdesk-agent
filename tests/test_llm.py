"""Tests for the optional Claude drafting path.

No network, ever. The Anthropic client is replaced with a fake, so these tests
verify our *contract with* the SDK -- that we degrade on failure, and that we
never trust the model's citations -- without needing a key or a live call.

The most important test here is
``test_fabricated_citation_is_stripped``: it proves that a model inventing a
policy filename cannot get that filename into the citation list.
"""

from __future__ import annotations

from typing import Any

import pytest

from src import config, llm
from src.graph import draft_response
from tests.conftest import make_state


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class _FakeBlock:
    """Mimics an SDK content block."""

    def __init__(self, text: str, block_type: str = "text") -> None:
        self.text = text
        self.type = block_type


class _FakeResponse:
    def __init__(self, blocks: list[_FakeBlock]) -> None:
        self.content = blocks


class _FakeMessages:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class _FakeClient:
    def __init__(self, outcome: Any) -> None:
        self.messages = _FakeMessages(outcome)


@pytest.fixture
def fake_anthropic(monkeypatch: pytest.MonkeyPatch):
    """Install a fake Anthropic client and enable the LLM path."""

    def _install(outcome: Any) -> _FakeClient:
        import anthropic

        client = _FakeClient(outcome)
        monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: client)
        # Re-enable the LLM path that conftest disables for every test.
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        return client

    return _install


CHUNKS: list[dict[str, Any]] = [
    {
        "text": "Parental Leave Policy > Entitlement\n\n18 weeks at full pay.",
        "source": "parental_leave.md",
        "heading": "Entitlement",
        "category": "hr_leave",
        "similarity": 0.9,
    }
]


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------
class TestLLMGating:
    def test_returns_none_when_no_api_key(self) -> None:
        """conftest clears the key, so this is the default state."""
        assert llm.draft_with_llm("q", "HR", CHUNKS, {}) is None

    def test_deterministic_flag_overrides_a_present_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The hard off-switch CI relies on."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
        monkeypatch.setenv("HELPDESK_DETERMINISTIC", "1")
        assert config.llm_enabled() is False
        assert llm.draft_with_llm("q", "HR", CHUNKS, {}) is None


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------
class TestLLMDegradation:
    def test_api_failure_returns_none_rather_than_raising(
        self, fake_anthropic: Any
    ) -> None:
        """A vendor having a bad minute must not take the agent down."""
        fake_anthropic(RuntimeError("503 service unavailable"))
        assert llm.draft_with_llm("q", "HR", CHUNKS, {}) is None

    def test_empty_response_returns_none(self, fake_anthropic: Any) -> None:
        fake_anthropic(_FakeResponse([_FakeBlock("   ")]))
        assert llm.draft_with_llm("q", "HR", CHUNKS, {}) is None

    def test_non_text_blocks_are_ignored(self, fake_anthropic: Any) -> None:
        fake_anthropic(
            _FakeResponse(
                [
                    _FakeBlock("ignored", block_type="thinking"),
                    _FakeBlock("kept [parental_leave.md]"),
                ]
            )
        )
        assert llm.draft_with_llm("q", "HR", CHUNKS, {}) == "kept [parental_leave.md]"


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------
class TestLLMRequest:
    def test_uses_the_configured_model_constant(self, fake_anthropic: Any) -> None:
        client = fake_anthropic(_FakeResponse([_FakeBlock("drafted")]))
        llm.draft_with_llm("q", "HR", CHUNKS, {})
        assert client.messages.calls[0]["model"] == config.model_for("anthropic")

    def test_sends_source_filenames_so_the_model_can_cite(
        self, fake_anthropic: Any
    ) -> None:
        client = fake_anthropic(_FakeResponse([_FakeBlock("drafted")]))
        llm.draft_with_llm("q", "HR", CHUNKS, {})
        user_content = client.messages.calls[0]["messages"][0]["content"]
        assert "parental_leave.md" in user_content

    def test_system_prompt_forbids_outside_knowledge(self, fake_anthropic: Any) -> None:
        client = fake_anthropic(_FakeResponse([_FakeBlock("drafted")]))
        llm.draft_with_llm("q", "HR", CHUNKS, {})
        assert "ONLY from the policy excerpts" in client.messages.calls[0]["system"]

    def test_absent_tool_facts_are_stated_explicitly(self) -> None:
        """Silence would let the model assume it may invent a balance."""
        assert "no employee or ticket records" in llm._format_facts({})

    def test_tool_facts_are_rendered_when_present(self) -> None:
        rendered = llm._format_facts({"employee:E1001": {"pto": 6.5}})
        assert "employee:E1001" in rendered


# ---------------------------------------------------------------------------
# The grounding guard -- the important one
# ---------------------------------------------------------------------------
class TestCitationVerification:
    def test_valid_citation_is_kept(self, fake_anthropic: Any) -> None:
        fake_anthropic(
            _FakeResponse([_FakeBlock("You get 18 weeks [parental_leave.md].")])
        )
        result = draft_response(make_state(retrieved=CHUNKS))
        assert result["drafted_by"] == "llm"
        assert result["citations"] == ["parental_leave.md"]

    def test_fabricated_citation_is_stripped(self, fake_anthropic: Any) -> None:
        """A model inventing a filename must not get it into the citations.

        This is why citations are reconciled against what was actually
        retrieved instead of being trusted from the draft text.
        """
        fake_anthropic(
            _FakeResponse(
                [_FakeBlock("You get 18 weeks [totally_made_up_policy.md].")]
            )
        )
        result = draft_response(make_state(retrieved=CHUNKS))
        assert result["citations"] == []

    def test_fabricated_citation_then_fails_self_check(
        self, fake_anthropic: Any
    ) -> None:
        """End of the chain: stripped citations trigger escalation."""
        from src.graph import route_after_self_check, self_check

        fake_anthropic(
            _FakeResponse([_FakeBlock("Invented [not_a_real_file.md].")])
        )
        state = make_state(retrieved=CHUNKS)
        state.update(draft_response(state))
        state.update(self_check(state))

        assert route_after_self_check(state) == "escalate_to_human"

    def test_mixed_real_and_invented_citations_keep_only_the_real(
        self, fake_anthropic: Any
    ) -> None:
        fake_anthropic(
            _FakeResponse(
                [_FakeBlock("See [parental_leave.md] and [invented.md].")]
            )
        )
        result = draft_response(make_state(retrieved=CHUNKS))
        assert result["citations"] == ["parental_leave.md"]

    def test_llm_failure_falls_back_to_the_template_drafter(
        self, fake_anthropic: Any
    ) -> None:
        """The agent still answers, just in plainer words."""
        fake_anthropic(RuntimeError("boom"))
        result = draft_response(make_state(retrieved=CHUNKS))
        assert result["drafted_by"] == "template"
        assert result["citations"] == ["parental_leave.md"]
        assert "[parental_leave.md]" in result["draft"]


# ---------------------------------------------------------------------------
# The provider fallback chain
# ---------------------------------------------------------------------------
class TestProviderChain:
    """Free tiers run out; the chain is what keeps the agent answering."""

    def test_no_keys_means_no_providers(self) -> None:
        assert config.llm_providers() == []
        assert config.llm_enabled() is False

    def test_chain_is_ordered_and_skips_missing_keys(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")
        # Groq has no key, so it must not appear.
        assert config.llm_providers() == ["openrouter"]

        monkeypatch.setenv("GROQ_API_KEY", "y")
        assert config.llm_providers() == ["groq", "openrouter"]

    def test_order_is_overridable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")
        monkeypatch.setenv("HELPDESK_LLM_PROVIDERS", "openrouter,groq")
        assert config.llm_providers() == ["openrouter", "groq"]

    def test_deterministic_flag_empties_the_chain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setenv("HELPDESK_DETERMINISTIC", "1")
        assert config.llm_providers() == []

    def test_per_provider_model_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Groq model name is meaningless to OpenRouter, hence per-provider."""
        monkeypatch.setenv("HELPDESK_MODEL_GROQ", "custom-groq-model")
        assert config.model_for("groq") == "custom-groq-model"
        assert config.model_for("openrouter") == config.DEFAULT_MODELS["openrouter"]

    def test_falls_through_to_second_provider_on_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The whole point: an exhausted Groq quota must reach OpenRouter."""
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")

        attempted: list[str] = []

        def fake(provider: str, user_message: str) -> str | None:
            attempted.append(provider)
            if provider == "groq":
                raise RuntimeError("429 rate limit exceeded")
            return "drafted by the backup [parental_leave.md]"

        monkeypatch.setattr(llm, "_draft_openai_compatible", fake)
        result = llm.draft_with_llm("q", "HR", CHUNKS, {})

        assert attempted == ["groq", "openrouter"]
        assert result == "drafted by the backup [parental_leave.md]"

    def test_first_success_short_circuits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")

        attempted: list[str] = []

        def fake(provider: str, user_message: str) -> str | None:
            attempted.append(provider)
            return "ok"

        monkeypatch.setattr(llm, "_draft_openai_compatible", fake)
        assert llm.draft_with_llm("q", "HR", CHUNKS, {}) == "ok"
        assert attempted == ["groq"]  # OpenRouter never touched

    def test_all_providers_failing_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Third level of degradation: the deterministic drafter."""
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")

        def fake(provider: str, user_message: str) -> str | None:
            raise RuntimeError("down")

        monkeypatch.setattr(llm, "_draft_openai_compatible", fake)
        assert llm.draft_with_llm("q", "HR", CHUNKS, {}) is None

    def test_empty_draft_moves_to_the_next_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")

        def fake(provider: str, user_message: str) -> str | None:
            return None if provider == "groq" else "second"

        monkeypatch.setattr(llm, "_draft_openai_compatible", fake)
        assert llm.draft_with_llm("q", "HR", CHUNKS, {}) == "second"


class TestAllowLLMGate:
    """The public deployment gates the model per request, via state."""

    def test_allow_llm_false_skips_the_model_entirely(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")

        called = []
        monkeypatch.setattr(
            llm, "_draft_openai_compatible",
            lambda p, m: called.append(p) or "should not be used",
        )

        result = draft_response(make_state(retrieved=CHUNKS, allow_llm=False))
        assert called == []
        assert result["drafted_by"] == "template"

    def test_allow_llm_true_uses_the_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setattr(
            llm, "_draft_openai_compatible",
            lambda p, m: "model draft [parental_leave.md]",
        )
        result = draft_response(make_state(retrieved=CHUNKS, allow_llm=True))
        assert result["drafted_by"] == "llm"


class TestCitationParsing:
    """Citations must survive the formatting models actually produce.

    Regression guard. A live Groq call returned "[ parental_leave.md ]" with
    padding inside the brackets; the original pattern required none, read the
    answer as uncited, and escalated it. The model had done nothing wrong.
    """

    @pytest.mark.parametrize(
        "drafted",
        [
            "see [parental_leave.md]",
            "see [ parental_leave.md ]",
            "see [  parental_leave.md]",
            "see [parental_leave.md  ]",
            "see\n[ parental_leave.md ]\n",
            # Observed live: the model appended the section heading.
            "see [ parental_leave.md - Entitlement ]",
            "see [parental_leave.md, Entitlement]",
            "see [Source: parental_leave.md]",
        ],
    )
    def test_padding_inside_brackets_still_counts(
        self, monkeypatch: pytest.MonkeyPatch, drafted: str
    ) -> None:
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setattr(
            llm, "_draft_openai_compatible", lambda p, m: drafted
        )
        result = draft_response(make_state(retrieved=CHUNKS, allow_llm=True))
        assert result["citations"] == ["parental_leave.md"]

    def test_grounding_is_not_loosened(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Padding is forgiven; inventing a source is not."""
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setattr(
            llm,
            "_draft_openai_compatible",
            lambda p, m: "see [ not_a_real_policy.md ]",
        )
        result = draft_response(make_state(retrieved=CHUNKS, allow_llm=True))
        assert "not_a_real_policy.md" not in result["citations"]

    def test_several_sources_in_one_bracket(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setattr(
            llm,
            "_draft_openai_compatible",
            lambda p, m: "see [parental_leave.md, not_a_real_policy.md]",
        )
        result = draft_response(make_state(retrieved=CHUNKS, allow_llm=True))
        assert result["citations"] == ["parental_leave.md"]

    def test_defaults_to_allowed_when_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Local CLI use must not need to opt in."""
        monkeypatch.delenv("HELPDESK_DETERMINISTIC", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "y")
        monkeypatch.setattr(
            llm, "_draft_openai_compatible",
            lambda p, m: "model draft [parental_leave.md]",
        )
        state = make_state(retrieved=CHUNKS)
        state.pop("allow_llm", None)
        assert draft_response(state)["drafted_by"] == "llm"
