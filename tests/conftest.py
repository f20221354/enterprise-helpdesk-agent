"""Shared pytest fixtures.

The guiding rule for this suite: tests must not depend on the network, on an
API key, or on how long a backoff actually sleeps. Everything below exists to
enforce one of those three.
"""

from __future__ import annotations

from typing import Any, Callable, Iterator

import pytest

from src import config, tools


@pytest.fixture(autouse=True)
def deterministic_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the deterministic drafting path for every test.

    ``autouse`` because a developer with a provider key in their shell -- or,
    more likely, in the ``.env`` that ``src.config`` loads at import -- should
    get exactly the same test results as CI. Tests that are *about* the LLM
    path opt back in explicitly by setting the one key they want.

    Every key in ``PROVIDER_KEY_ENV`` is cleared, not a hand-written list.
    That list went stale once already: when the chain grew from Anthropic
    alone to groq -> openrouter -> anthropic, this fixture still cleared only
    ANTHROPIC_API_KEY, so a test that set GROQ_API_KEY to a fake value left
    the *real* OPENROUTER_API_KEY in place behind it. The chain fell through
    to it and the suite made live, billable API calls while appearing to use
    fakes. Deriving the list from config means adding a provider cannot
    reintroduce that.
    """
    monkeypatch.setenv("HELPDESK_DETERMINISTIC", "1")
    for env_var in config.PROVIDER_KEY_ENV.values():
        monkeypatch.delenv(env_var, raising=False)


@pytest.fixture(autouse=True)
def clean_flaky_state() -> Iterator[None]:
    """Reset fault-injection counters between tests.

    Without this, a test that exhausts a flaky id's failure budget leaks that
    state into the next test and makes ordering significant.
    """
    tools.reset_flaky_state()
    yield
    tools.reset_flaky_state()


@pytest.fixture
def auth_token() -> str:
    """The valid token, read from config rather than hard-coded."""
    return config.HELPDESK_API_TOKEN


@pytest.fixture
def no_sleep() -> Callable[[float], None]:
    """A drop-in for ``time.sleep`` that records calls instead of waiting.

    Injected into ``with_retry`` so backoff is asserted on, not endured.
    """

    def _sleep(seconds: float) -> None:
        _sleep.calls.append(seconds)  # type: ignore[attr-defined]

    _sleep.calls = []  # type: ignore[attr-defined]
    return _sleep


def make_state(**overrides: Any) -> dict[str, Any]:
    """Build a plausible mid-graph state for testing routing in isolation.

    Routing functions are pure, so they can be tested against synthetic state
    without running retrieval or touching Chroma. That keeps the edge tests
    fast and makes a failure point at the edge logic rather than at embedding
    behaviour.
    """
    state: dict[str, Any] = {
        "request_id": "REQ-TEST",
        "requester_id": None,
        "request_text": "test request",
        "category": "hr_leave",
        "category_confidence": 0.9,
        "category_scores": {},
        "query_hints": [],
        "retrieved": [
            {
                "text": "Paid Time Off Policy > Carryover\n\nSome policy text.",
                "source": "paid_time_off.md",
                "policy_id": "POL-HR-001",
                "category": "hr_leave",
                "title": "Paid Time Off Policy",
                "heading": "Carryover",
                "similarity": 0.8,
            }
        ],
        "retrieval_confidence": 0.8,
        "tool_facts": {},
        "tool_errors": [],
        "draft": "A sufficiently long drafted reply. " * 5,
        "citations": ["paid_time_off.md"],
        "drafted_by": "template",
        "checks": [],
        "confidence": 0.8,
        "trace": [],
    }
    state.update(overrides)
    return state
