"""Tests for the escalation edges -- the agent's refusal behaviour.

This is the most important file in the suite. Everything else decides how well
the agent answers; these tests decide whether it knows when *not* to. A
regression here means the agent confidently sends an ungrounded reply to a
real employee, which is the failure mode the whole design exists to prevent.
"""

from __future__ import annotations

import pytest

from src import config
from src.graph import (
    _escalation_reason,
    escalate_to_human,
    route_after_classify,
    route_after_retrieval,
    route_after_self_check,
    self_check,
)
from tests.conftest import make_state


# ---------------------------------------------------------------------------
# Edge 1: after classification
# ---------------------------------------------------------------------------
class TestRouteAfterClassify:
    def test_confident_known_category_proceeds(self) -> None:
        state = make_state(category="hr_leave", category_confidence=0.9)
        assert route_after_classify(state) == "retrieve_policy"

    def test_unknown_category_escalates(self) -> None:
        state = make_state(category="unknown", category_confidence=0.0)
        assert route_after_classify(state) == "escalate_to_human"

    def test_low_confidence_escalates(self) -> None:
        state = make_state(
            category="hr_leave",
            category_confidence=config.MIN_CATEGORY_CONFIDENCE - 0.01,
        )
        assert route_after_classify(state) == "escalate_to_human"

    def test_threshold_is_inclusive(self) -> None:
        """Exactly at the threshold is good enough; the gate is 'below'."""
        state = make_state(
            category="hr_leave", category_confidence=config.MIN_CATEGORY_CONFIDENCE
        )
        assert route_after_classify(state) == "retrieve_policy"

    def test_missing_referenced_data_escalates_even_when_confident(self) -> None:
        """A resolvable category does not excuse an unreadable record."""
        state = make_state(
            category="it_access",
            category_confidence=1.0,
            tool_errors=["ticket TKT-9999: no ticket found with id 'TKT-9999'"],
        )
        assert route_after_classify(state) == "escalate_to_human"


# ---------------------------------------------------------------------------
# Edge 2: after retrieval
# ---------------------------------------------------------------------------
class TestRouteAfterRetrieval:
    def test_relevant_policy_proceeds_to_drafting(self) -> None:
        assert route_after_retrieval(make_state()) == "draft_response"

    def test_no_policy_match_escalates(self) -> None:
        """Refuse rather than guess: nothing to ground an answer in."""
        state = make_state(retrieved=[], retrieval_confidence=0.0)
        assert route_after_retrieval(state) == "escalate_to_human"

    def test_tool_failure_escalates(self) -> None:
        state = make_state(tool_errors=["employee E9999: no employee found"])
        assert route_after_retrieval(state) == "escalate_to_human"


# ---------------------------------------------------------------------------
# Edge 3: after self-check
# ---------------------------------------------------------------------------
class TestRouteAfterSelfCheck:
    def test_high_confidence_grounded_draft_is_answered(self) -> None:
        state = self_check(make_state())
        merged = make_state(**state)
        assert route_after_self_check(merged) == "answer"

    def test_low_confidence_escalates(self) -> None:
        state = make_state(
            confidence=config.MIN_ANSWER_CONFIDENCE - 0.01,
            checks=[{"name": "has_citations", "passed": True, "detail": ""}],
        )
        assert route_after_self_check(state) == "escalate_to_human"

    def test_missing_citations_escalate_regardless_of_confidence(self) -> None:
        """An uncited answer must never be auto-sent, however confident."""
        state = make_state(
            confidence=0.99,
            checks=[{"name": "has_citations", "passed": False, "detail": "0"}],
        )
        assert route_after_self_check(state) == "escalate_to_human"

    def test_ungrounded_citations_escalate_regardless_of_confidence(self) -> None:
        """Catches a fabricated source filename."""
        state = make_state(
            confidence=0.99,
            checks=[
                {"name": "has_citations", "passed": True, "detail": "1"},
                {"name": "citations_grounded", "passed": False, "detail": "mismatch"},
            ],
        )
        assert route_after_self_check(state) == "escalate_to_human"


# ---------------------------------------------------------------------------
# The self_check node itself
# ---------------------------------------------------------------------------
class TestSelfCheck:
    def test_clean_state_passes_every_check(self) -> None:
        result = self_check(make_state())
        assert all(check["passed"] for check in result["checks"])

    def test_detects_fabricated_citation(self) -> None:
        """A citation naming a file we never retrieved must fail."""
        result = self_check(make_state(citations=["invented_policy.md"]))
        grounded = next(
            c for c in result["checks"] if c["name"] == "citations_grounded"
        )
        assert grounded["passed"] is False

    def test_detects_empty_citations(self) -> None:
        result = self_check(make_state(citations=[]))
        has_citations = next(
            c for c in result["checks"] if c["name"] == "has_citations"
        )
        assert has_citations["passed"] is False

    def test_detects_stub_draft(self) -> None:
        result = self_check(make_state(draft="ok"))
        substantive = next(
            c for c in result["checks"] if c["name"] == "draft_is_substantive"
        )
        assert substantive["passed"] is False

    def test_detects_category_policy_mismatch(self) -> None:
        """Classified as HR but the best policy is an IT one."""
        result = self_check(make_state(category="it_hardware"))
        agreement = next(
            c for c in result["checks"] if c["name"] == "category_agrees_with_policy"
        )
        assert agreement["passed"] is False

    def test_failures_compound_to_reduce_confidence(self) -> None:
        clean = self_check(make_state())["confidence"]
        one_failure = self_check(make_state(category="it_hardware"))["confidence"]
        two_failures = self_check(
            make_state(category="it_hardware", citations=[])
        )["confidence"]

        assert clean > one_failure > two_failures

    def test_enough_failures_drop_below_the_answer_threshold(self) -> None:
        """The penalty has to be strong enough to actually change the outcome."""
        result = self_check(
            make_state(category="it_hardware", citations=[], draft="short")
        )
        assert result["confidence"] < config.MIN_ANSWER_CONFIDENCE

    def test_self_check_never_edits_the_draft(self) -> None:
        """A verifier that can rewrite tends to rationalise. It must not."""
        state = make_state()
        result = self_check(state)
        assert "draft" not in result


# ---------------------------------------------------------------------------
# The escalation node
# ---------------------------------------------------------------------------
class TestEscalateToHuman:
    def test_sets_escalated_status(self) -> None:
        result = escalate_to_human(make_state(category="hr_leave"))
        assert result["status"] == "escalated"

    @pytest.mark.parametrize(
        ("category", "queue"),
        [
            ("it_access", "helpdesk-it-tier2"),
            ("hr_leave", "hr-people-ops"),
            ("hr_payroll", "hr-payroll"),
            ("security_incident", "security-oncall"),
            ("unknown", "helpdesk-triage"),
        ],
    )
    def test_routes_to_the_right_queue(self, category: str, queue: str) -> None:
        """Escalation is a destination, not just a flag."""
        result = escalate_to_human(make_state(category=category))
        assert result["escalation_queue"] == queue

    def test_unmapped_category_falls_back_to_triage(self) -> None:
        result = escalate_to_human(make_state(category="something_new"))
        assert result["escalation_queue"] == "helpdesk-triage"

    def test_reason_is_always_populated(self) -> None:
        result = escalate_to_human(make_state(category="hr_leave", confidence=0.1))
        assert result["escalation_reason"]


class TestEscalationReason:
    def test_missing_data_outranks_unknown_category(self) -> None:
        """The human must be told the real blocker, not a downstream symptom."""
        reason = _escalation_reason(
            make_state(
                category="unknown",
                tool_errors=["ticket TKT-9999: no ticket found with id 'TKT-9999'"],
            )
        )
        assert "could not be read" in reason
        assert "TKT-9999" in reason

    def test_unknown_category_reason(self) -> None:
        reason = _escalation_reason(make_state(category="unknown", tool_errors=[]))
        assert "category" in reason.lower()

    def test_no_policy_match_reason_mentions_grounding(self) -> None:
        reason = _escalation_reason(
            make_state(retrieved=[], retrieval_confidence=0.0, tool_errors=[])
        )
        assert "grounded" in reason.lower() or "no policy" in reason.lower()

    def test_failed_checks_are_named(self) -> None:
        reason = _escalation_reason(
            make_state(
                checks=[
                    {"name": "citations_grounded", "passed": False, "detail": ""},
                ],
                confidence=0.2,
            )
        )
        assert "citations_grounded" in reason
