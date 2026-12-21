"""End-to-end tests that exercise the compiled graph against real Chroma.

Marked ``integration`` because they load the ONNX embedding model and read the
persisted vector store, which makes them much slower than the unit tests.
Deselect with ``pytest -m 'not integration'``.

These require ``python -m src.ingest`` to have been run first.
"""

from __future__ import annotations

import pytest

from src import config
from src.agent import run_agent

pytestmark = pytest.mark.integration


class TestAnswerPath:
    def test_clear_question_is_answered_with_a_citation(self) -> None:
        state = run_agent("How many weeks of parental leave am I entitled to?")
        assert state["status"] == "answered"
        assert "parental_leave.md" in state["citations"]

    def test_every_citation_was_actually_retrieved(self) -> None:
        """The core grounding guarantee: no citation without a source chunk."""
        state = run_agent("Can I carry unused holiday into next year?")
        retrieved_sources = {chunk["source"] for chunk in state["retrieved"]}
        assert set(state["citations"]) <= retrieved_sources

    def test_draft_contains_an_inline_citation_marker(self) -> None:
        state = run_agent("How do I report a phishing email?")
        assert state["status"] == "answered"
        assert any(f"[{source}]" in state["draft"] for source in state["citations"])

    def test_tool_facts_are_woven_into_a_leave_answer(self) -> None:
        """A real balance, not just the general rule."""
        state = run_agent("How many PTO days do I have left?", requester_id="E1001")
        assert state["status"] == "answered"
        assert "6.5" in state["draft"]  # E1001's actual remaining balance

    def test_irrelevant_facts_are_left_out(self) -> None:
        """A VPN answer must not quote the requester's PTO balance back at them."""
        state = run_agent("My VPN will not connect", requester_id="E1001")
        assert "PTO day(s) remaining" not in state["draft"]


class TestEscalationPath:
    def test_out_of_scope_question_escalates(self) -> None:
        state = run_agent("Can I bring my dog into the office?")
        assert state["status"] == "escalated"
        assert state["escalation_queue"] == "helpdesk-triage"
        assert state["escalation_reason"]

    def test_escalation_produces_no_answer_to_send(self) -> None:
        state = run_agent("Can I bring my dog into the office?")
        assert not state.get("citations")

    def test_missing_referenced_record_escalates_with_the_right_reason(self) -> None:
        state = run_agent("What is the status of TKT-9999?")
        assert state["status"] == "escalated"
        assert "could not be read" in state["escalation_reason"]
        assert "TKT-9999" in state["escalation_reason"]


class TestCategoryAwareRanking:
    """Regression: the classifier's verdict must inform retrieval order."""

    def test_stolen_laptop_ranks_security_policy_first(self) -> None:
        """Raw cosine put the hardware policy first; the prior corrects it.

        'Damaged, lost, or stolen equipment' in the hardware policy embeds
        closer to this request than the security policy does, so without the
        category prior the agent cites the wrong document on a real incident.
        """
        state = run_agent("My work laptop was stolen from my car last night.")
        assert state["category"] == "security_incident"
        assert state["retrieved"][0]["category"] == "security_incident"
        assert state["status"] == "answered"

    def test_reported_similarity_is_unboosted(self) -> None:
        """We rank on the boosted score but report and gate on the true one."""
        state = run_agent("My work laptop was stolen from my car last night.")
        top = state["retrieved"][0]
        assert top["ranking_score"] > top["similarity"]
        assert state["retrieval_confidence"] == top["similarity"]


class TestQueryExpansion:
    def test_ticket_reference_drives_both_category_and_retrieval(self) -> None:
        """'TKT-4471' carries no searchable meaning; its subject line does."""
        state = run_agent("Can you tell me what is happening with TKT-4471?")
        assert state["category"] == "it_access"
        assert state["query_hints"] == ["VPN disconnects every few minutes"]
        assert "vpn_and_remote_access.md" in state["citations"]
        assert "TKT-4471" in state["draft"]


class TestTraceAndAudit:
    def test_trace_records_the_full_path(self) -> None:
        state = run_agent("How much parental leave do I get?")
        joined = " | ".join(state["trace"])
        for node in ("classify_request", "retrieve_policy", "draft_response", "self_check"):
            assert node in joined

    def test_escalated_run_records_the_escalation_node(self) -> None:
        state = run_agent("Can I bring my dog into the office?")
        assert any("escalate_to_human" in line for line in state["trace"])

    def test_deterministic_mode_uses_the_template_drafter(self) -> None:
        """conftest forces HELPDESK_DETERMINISTIC=1 for every test."""
        assert not config.llm_enabled()
        state = run_agent("How much parental leave do I get?")
        assert state["drafted_by"] == "template"

    def test_runs_are_reproducible(self) -> None:
        """Same input, same output -- the property the eval depends on."""
        first = run_agent("How much parental leave do I get?", request_id="FIXED")
        second = run_agent("How much parental leave do I get?", request_id="FIXED")
        assert first["draft"] == second["draft"]
        assert first["confidence"] == second["confidence"]
