"""Tests for the ``classify_request`` node.

The classifier is the first gate in the graph, and everything downstream
inherits its mistakes, so it gets tested on three axes: does it pick the right
category, does its confidence actually track uncertainty, and does it use the
structured evidence available to it (referenced tickets).
"""

from __future__ import annotations

import pytest

from src import config
from src.graph import CATEGORY_KEYWORDS, classify_request, score_categories


class TestScoreCategories:
    def test_word_boundaries_prevent_substring_matches(self) -> None:
        """'account' must not fire inside 'accountant'."""
        scores = score_categories("I am an accountant in the finance team")
        assert scores["it_access"] == 0.0

    def test_phrases_are_matched_as_phrases(self) -> None:
        assert score_categories("I am locked out")["it_access"] > 0
        # The individual words apart should not trigger the phrase weight.
        assert score_categories("the lock is out of order")["it_access"] == 0.0

    def test_matching_is_case_insensitive(self) -> None:
        assert score_categories("PHISHING EMAIL") == score_categories("phishing email")

    @pytest.mark.parametrize(
        "text",
        [
            "I need this software install",
            "I need this software installed",
            "I need this software installing",
        ],
    )
    def test_common_inflections_are_matched(self, text: str) -> None:
        """Regression: the golden eval caught 'installed' scoring zero.

        Keyword matching that only knows the bare stem silently loses evidence,
        and the request gets escalated for 'low confidence' when the real cause
        is a morphology gap.
        """
        assert score_categories(text)["it_access"] > 0

    def test_inflection_matching_does_not_overreach(self) -> None:
        """The suffix set is closed precisely so this keeps working.

        A naive ``\\w*`` suffix would make 'account' match 'accountant' and
        route finance staff to the access queue.
        """
        assert score_categories("I am an accountant")["it_access"] == 0.0

    def test_unrelated_text_scores_zero_everywhere(self) -> None:
        assert set(score_categories("what is the capital of France").values()) == {0.0}

    def test_every_category_has_keywords(self) -> None:
        """Guards against adding a Category literal and forgetting the keywords."""
        assert set(CATEGORY_KEYWORDS) == set(config.KNOWN_CATEGORIES)


class TestClassifyRequest:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("I forgot my password and I'm locked out", "it_access"),
            ("The VPN won't connect from home", "it_access"),
            ("I need a second monitor for my desk", "it_hardware"),
            ("My laptop is damaged and needs replacement", "it_hardware"),
            ("How many PTO days do I get per year?", "hr_leave"),
            ("How much parental leave am I entitled to?", "hr_leave"),
            ("When will my expense claim be reimbursed?", "hr_payroll"),
            ("I can't find my payslip for November", "hr_payroll"),
            ("I received a phishing email this morning", "security_incident"),
            ("My laptop was stolen from a cafe", "security_incident"),
        ],
    )
    def test_classifies_representative_requests(self, text: str, expected: str) -> None:
        result = classify_request({"request_text": text})
        assert result["category"] == expected

    def test_stolen_device_outranks_hardware(self) -> None:
        """Policy precedence encoded in the weights: security beats hardware.

        The security incident policy explicitly says the security report takes
        priority over the hardware replacement ticket, so the classifier has to
        agree or the agent will cite the wrong policy on a real incident.
        """
        result = classify_request({"request_text": "My laptop was stolen"})
        assert result["category"] == "security_incident"
        assert result["category_scores"]["security_incident"] > (
            result["category_scores"]["it_hardware"]
        )

    def test_unknown_when_no_evidence(self) -> None:
        result = classify_request({"request_text": "Can I bring my dog to the office?"})
        assert result["category"] == "unknown"
        assert result["category_confidence"] == 0.0

    def test_confidence_is_high_for_unambiguous_request(self) -> None:
        result = classify_request({"request_text": "How much parental leave do I get?"})
        assert result["category_confidence"] >= config.MIN_CATEGORY_CONFIDENCE
        assert result["category_confidence"] == pytest.approx(1.0)

    def test_confidence_drops_when_categories_compete(self) -> None:
        """A request pulling two ways must score lower than a clean one."""
        clean = classify_request({"request_text": "How much parental leave do I get?"})
        mixed = classify_request(
            {"request_text": "I need a password reset and also my payslip"}
        )
        assert mixed["category_confidence"] < clean["category_confidence"]

    def test_confidence_is_bounded(self) -> None:
        result = classify_request(
            {"request_text": "password password vpn mfa sso locked out " * 10}
        )
        assert 0.0 <= result["category_confidence"] <= 1.0

    def test_trace_is_recorded(self) -> None:
        result = classify_request({"request_text": "I need a new keyboard"})
        assert any("classify_request" in line for line in result["trace"])


class TestTicketReferenceEvidence:
    """A referenced ticket is structured evidence the prose does not carry."""

    def test_ticket_reference_supplies_the_category(self) -> None:
        # This text has no category keywords at all.
        result = classify_request(
            {"request_text": "Can you check what's happening with TKT-4471?"}
        )
        assert result["category"] == "it_access"  # the ticket's own category
        assert result["category_confidence"] >= config.MIN_CATEGORY_CONFIDENCE

    def test_ticket_subject_is_captured_for_query_expansion(self) -> None:
        result = classify_request({"request_text": "Any update on TKT-4471?"})
        assert result["query_hints"] == ["VPN disconnects every few minutes"]

    def test_unreadable_ticket_is_recorded_as_a_tool_error(self) -> None:
        """Missing data must be reported as missing data, not as confusion."""
        result = classify_request({"request_text": "What's the status of TKT-9999?"})
        assert result["tool_errors"]
        assert "TKT-9999" in result["tool_errors"][0]

    def test_ticket_reference_is_case_insensitive(self) -> None:
        result = classify_request({"request_text": "update on tkt-4388 please"})
        assert result["category"] == "it_hardware"

    def test_no_ticket_reference_leaves_hints_empty(self) -> None:
        result = classify_request({"request_text": "I need a new keyboard"})
        assert result["query_hints"] == []
        assert result["tool_errors"] == []
