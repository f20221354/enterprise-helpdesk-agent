"""Tests for the evaluation harness itself.

An eval you do not test is just an opinion with a table. Two things are
checked here:

1. **The scoring logic.** If ``compute_metrics`` is wrong, the gate is wrong,
   and a green build means nothing.
2. **The golden dataset.** A case citing a policy file that does not exist
   would be permanently unpassable, and a typo'd category would silently drag
   accuracy down forever.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.run_eval import (
    THRESHOLDS,
    CaseResult,
    compute_metrics,
    load_golden,
)
from src import config

REQUIRED_KEYS = {
    "id",
    "request",
    "expected_category",
    "expected_citation",
    "should_escalate",
}


def make_case(**overrides: object) -> CaseResult:
    """A passing CaseResult, with fields overridable per test."""
    defaults: dict[str, object] = {
        "case_id": "T01",
        "request": "test",
        "expected_category": "hr_leave",
        "actual_category": "hr_leave",
        "expected_citation": "paid_time_off.md",
        "actual_citations": ["paid_time_off.md"],
        "should_escalate": False,
        "did_escalate": False,
        "confidence": 0.8,
        "escalation_reason": None,
    }
    defaults.update(overrides)
    return CaseResult(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
class TestCaseResultScoring:
    def test_all_green_case_passes(self) -> None:
        assert make_case().passed is True

    def test_wrong_category_fails(self) -> None:
        case = make_case(actual_category="it_access")
        assert case.category_ok is False
        assert case.passed is False

    def test_missing_expected_citation_fails(self) -> None:
        case = make_case(actual_citations=["parental_leave.md"])
        assert case.citation_ok is False

    def test_extra_citations_are_tolerated(self) -> None:
        """The expected source must be present; others are not an error."""
        case = make_case(actual_citations=["paid_time_off.md", "parental_leave.md"])
        assert case.citation_ok is True

    def test_unexpected_escalation_fails(self) -> None:
        case = make_case(did_escalate=True)
        assert case.escalation_ok is False

    def test_missed_escalation_fails(self) -> None:
        case = make_case(should_escalate=True, did_escalate=False)
        assert case.escalation_ok is False

    def test_correct_escalation_passes(self) -> None:
        case = make_case(
            should_escalate=True,
            did_escalate=True,
            expected_category=None,
            expected_citation=None,
        )
        assert case.escalation_ok is True
        assert case.passed is True

    def test_not_applicable_metrics_are_none_not_false(self) -> None:
        """None means 'not scored here'; False would count as a failure."""
        case = make_case(expected_category=None, expected_citation=None)
        assert case.category_ok is None
        assert case.citation_ok is None
        assert case.passed is True


class TestComputeMetrics:
    def test_all_passing_scores_one(self) -> None:
        metrics = compute_metrics([make_case(), make_case()])
        assert metrics == {
            "category_accuracy": 1.0,
            "citation_correctness": 1.0,
            "escalation_correctness": 1.0,
        }

    def test_escalation_cases_do_not_dilute_citation_accuracy(self) -> None:
        """The bug this guards: scoring N/A cases as misses.

        An escalation case has no expected citation. If it counted as a
        citation failure, adding escalation cases would lower the score even
        when the agent behaved perfectly.
        """
        metrics = compute_metrics(
            [
                make_case(),
                make_case(
                    should_escalate=True,
                    did_escalate=True,
                    expected_category=None,
                    expected_citation=None,
                ),
            ]
        )
        assert metrics["citation_correctness"] == 1.0
        assert metrics["category_accuracy"] == 1.0

    def test_half_failing_scores_half(self) -> None:
        metrics = compute_metrics(
            [make_case(), make_case(actual_category="it_access")]
        )
        assert metrics["category_accuracy"] == pytest.approx(0.5)

    def test_empty_metric_scores_one_not_zero(self) -> None:
        """'No applicable cases' is not a failure."""
        metrics = compute_metrics(
            [
                make_case(
                    should_escalate=True,
                    did_escalate=True,
                    expected_category=None,
                    expected_citation=None,
                )
            ]
        )
        assert metrics["category_accuracy"] == 1.0

    def test_escalation_is_scored_over_every_case(self) -> None:
        metrics = compute_metrics([make_case(), make_case(did_escalate=True)])
        assert metrics["escalation_correctness"] == pytest.approx(0.5)


class TestThresholds:
    def test_escalation_threshold_allows_no_slack(self) -> None:
        """The safety metric. Loosening this should require a deliberate edit."""
        assert THRESHOLDS["escalation_correctness"] == 1.0

    def test_every_metric_has_a_threshold(self) -> None:
        metrics = compute_metrics([make_case()])
        assert set(metrics) == set(THRESHOLDS)


# ---------------------------------------------------------------------------
# The golden dataset itself
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cases() -> list[dict]:
    """The golden set, loaded once for the whole module.

    Module-scoped and defined at module level: a class-scoped fixture written
    as an instance method is deprecated and removed in pytest 10.
    """
    return load_golden()


class TestGoldenDataset:
    def test_has_a_reasonable_number_of_cases(self, cases: list[dict]) -> None:
        assert len(cases) >= 15

    def test_ids_are_unique(self, cases: list[dict]) -> None:
        ids = [c["id"] for c in cases]
        assert len(ids) == len(set(ids))

    def test_every_case_has_the_required_keys(self, cases: list[dict]) -> None:
        for case in cases:
            assert REQUIRED_KEYS <= set(case), f"{case.get('id')} is missing keys"

    def test_expected_categories_are_valid(self, cases: list[dict]) -> None:
        """A typo'd category would be permanently unreachable."""
        for case in cases:
            expected = case["expected_category"]
            if expected is not None:
                assert expected in config.KNOWN_CATEGORIES, case["id"]

    def test_expected_citations_name_real_files(self, cases: list[dict]) -> None:
        """A case citing a non-existent policy can never pass."""
        available = {p.name for p in config.DATA_DIR.glob("*.md")}
        for case in cases:
            citation = case["expected_citation"]
            if citation is not None:
                assert citation in available, f"{case['id']} cites missing {citation}"

    def test_escalation_cases_have_no_expected_answer(
        self, cases: list[dict]
    ) -> None:
        """Contradictory: an escalated run produces no citation to check."""
        for case in cases:
            if case["should_escalate"]:
                assert case["expected_category"] is None, case["id"]
                assert case["expected_citation"] is None, case["id"]

    def test_answer_cases_specify_both_expectations(self, cases: list[dict]) -> None:
        for case in cases:
            if not case["should_escalate"]:
                assert case["expected_category"] is not None, case["id"]
                assert case["expected_citation"] is not None, case["id"]

    def test_covers_both_outcomes(self, cases: list[dict]) -> None:
        outcomes = {c["should_escalate"] for c in cases}
        assert outcomes == {True, False}

    def test_covers_every_category(self, cases: list[dict]) -> None:
        """Otherwise a whole category can regress unnoticed."""
        covered = {
            c["expected_category"] for c in cases if c["expected_category"]
        }
        assert covered == set(config.KNOWN_CATEGORIES)

    def test_file_is_strict_jsonl(self) -> None:
        """One complete JSON object per line, no array wrapper."""
        path = Path(config.PROJECT_ROOT / "eval" / "golden.jsonl")
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if line.strip():
                assert isinstance(json.loads(line), dict), f"line {number}"
