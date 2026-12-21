"""Golden-dataset evaluation harness.

Runs the agent over ``eval/golden.jsonl`` and reports three metrics, per case
and overall. Exits non-zero if any metric falls below its threshold, which is
what makes this usable as a CI gate rather than a report nobody reads.

The three metrics
-----------------
``category_accuracy``
    Did the triage step pick the right queue? Scored only on cases that have an
    expected category (escalation cases have none by definition).

``citation_correctness``
    Did the reply cite the policy file it was supposed to? This is the metric
    that catches silent RAG regressions -- a retrieval change that still
    produces fluent answers from the *wrong* document.

``escalation_correctness``
    Did the agent answer when it should have, and escalate when it should
    have? Scored on every case.

Why these three, and why scored separately
------------------------------------------
They fail independently and have different costs. A wrong category sends a
ticket to the wrong team (annoying). A wrong citation means a confidently
wrong answer to an employee (bad). A missed escalation means the agent guessed
where it should have deferred (worst). Averaging them into one number would
let a good score on the cheap metric hide a regression in the expensive one,
so each gets its own threshold.

A note on determinism: the harness forces ``HELPDESK_DETERMINISTIC=1`` before
importing the agent, so these numbers are reproducible and a diff between two
runs is always a real change, never model variance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Force the deterministic path *before* the agent imports config, so a
# developer's exported ANTHROPIC_API_KEY cannot change the result.
os.environ["HELPDESK_DETERMINISTIC"] = "1"

# Make the repo root importable when run as `python eval/run_eval.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent import run_agent  # noqa: E402

GOLDEN_PATH = REPO_ROOT / "eval" / "golden.jsonl"


# ---------------------------------------------------------------------------
# Thresholds -- the CI gate
# ---------------------------------------------------------------------------
# Set just below current performance, not at 100%. A gate pinned to a perfect
# score turns every ordinary improvement into a red build; a gate set too low
# never fires. These catch a real regression while tolerating one borderline
# retrieval flip.
THRESHOLDS: dict[str, float] = {
    "category_accuracy": 0.90,
    "citation_correctness": 0.90,
    "escalation_correctness": 1.00,  # the safety metric; no slack allowed
}


@dataclass
class CaseResult:
    """One scored golden case."""

    case_id: str
    request: str
    expected_category: str | None
    actual_category: str
    expected_citation: str | None
    actual_citations: list[str]
    should_escalate: bool
    did_escalate: bool
    confidence: float
    escalation_reason: str | None

    # --- per-metric outcomes; None means "not applicable to this case" ---
    @property
    def category_ok(self) -> bool | None:
        if self.expected_category is None:
            return None
        return self.actual_category == self.expected_category

    @property
    def citation_ok(self) -> bool | None:
        if self.expected_citation is None:
            return None
        return self.expected_citation in self.actual_citations

    @property
    def escalation_ok(self) -> bool:
        return self.did_escalate == self.should_escalate

    @property
    def passed(self) -> bool:
        """A case passes only if every applicable metric passed."""
        return all(
            outcome is not False
            for outcome in (self.category_ok, self.citation_ok, self.escalation_ok)
        )


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    """Read the golden set, skipping blank lines."""
    if not path.exists():
        raise FileNotFoundError(f"golden dataset not found at {path}")

    cases: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
    return cases


def run_case(case: dict[str, Any]) -> CaseResult:
    """Run one golden case through the agent and score it."""
    state = run_agent(
        case["request"],
        requester_id=case.get("requester_id"),
        request_id=case["id"],
    )

    return CaseResult(
        case_id=case["id"],
        request=case["request"],
        expected_category=case.get("expected_category"),
        actual_category=state.get("category", "unknown"),
        expected_citation=case.get("expected_citation"),
        actual_citations=list(state.get("citations", [])),
        should_escalate=bool(case["should_escalate"]),
        did_escalate=state.get("status") == "escalated",
        confidence=float(state.get("confidence", 0.0)),
        escalation_reason=state.get("escalation_reason"),
    )


def compute_metrics(results: list[CaseResult]) -> dict[str, float]:
    """Aggregate per-case outcomes into the three headline metrics.

    Each metric is scored only over the cases where it applies, so an
    escalation case cannot dilute citation accuracy by counting as a miss.
    """

    def ratio(values: list[bool]) -> float:
        # An empty metric scores 1.0 rather than 0.0: "no applicable cases" is
        # not a failure, and scoring it as one would make the gate nonsense.
        return sum(values) / len(values) if values else 1.0

    return {
        "category_accuracy": ratio(
            [r.category_ok for r in results if r.category_ok is not None]
        ),
        "citation_correctness": ratio(
            [r.citation_ok for r in results if r.citation_ok is not None]
        ),
        "escalation_correctness": ratio([r.escalation_ok for r in results]),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _mark(outcome: bool | None) -> str:
    if outcome is None:
        return " -- "
    return " PASS" if outcome else " FAIL"


def print_report(results: list[CaseResult], metrics: dict[str, float]) -> None:
    """Print a per-case table followed by the aggregate metrics."""
    print()
    print("=" * 92)
    print("GOLDEN DATASET EVALUATION")
    print("=" * 92)
    print(
        f"{'ID':<5} {'CAT':<6} {'CITE':<6} {'ESC':<6} {'CONF':<6} "
        f"{'CATEGORY':<18} REQUEST"
    )
    print("-" * 92)

    for result in results:
        request = result.request
        if len(request) > 36:
            request = request[:33] + "..."
        print(
            f"{result.case_id:<5} "
            f"{_mark(result.category_ok):<6} "
            f"{_mark(result.citation_ok):<6} "
            f"{_mark(result.escalation_ok):<6} "
            f"{result.confidence:<6.2f} "
            f"{result.actual_category:<18} {request}"
        )

    # Explain every failure; a bare FAIL column is not actionable.
    failures = [r for r in results if not r.passed]
    if failures:
        print()
        print("-" * 92)
        print("FAILURE DETAIL")
        print("-" * 92)
        for result in failures:
            print(f"  [{result.case_id}] {result.request}")
            if result.category_ok is False:
                print(
                    f"      category:  expected {result.expected_category!r}, "
                    f"got {result.actual_category!r}"
                )
            if result.citation_ok is False:
                print(
                    f"      citation:  expected {result.expected_citation!r}, "
                    f"got {result.actual_citations}"
                )
            if not result.escalation_ok:
                expected = "escalate" if result.should_escalate else "answer"
                actual = "escalated" if result.did_escalate else "answered"
                print(f"      escalation: expected to {expected}, but {actual}")
                if result.escalation_reason:
                    print(f"      reason:    {result.escalation_reason}")

    print()
    print("=" * 92)
    print("METRICS")
    print("=" * 92)
    for name, value in metrics.items():
        threshold = THRESHOLDS[name]
        status = "PASS" if value >= threshold else "FAIL"
        print(
            f"  {name:<24} {value:>6.1%}   (threshold {threshold:>5.0%})   [{status}]"
        )

    passed = sum(1 for r in results if r.passed)
    print()
    print(f"  {passed}/{len(results)} cases passed every applicable metric.")
    print("=" * 92)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the golden-dataset eval.")
    parser.add_argument(
        "--golden", type=Path, default=GOLDEN_PATH, help="path to golden.jsonl"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit machine-readable results"
    )
    args = parser.parse_args(argv)

    cases = load_golden(args.golden)
    results = [run_case(case) for case in cases]
    metrics = compute_metrics(results)

    if args.json:
        print(
            json.dumps(
                {
                    "metrics": metrics,
                    "thresholds": THRESHOLDS,
                    "cases": [
                        {
                            "id": r.case_id,
                            "category_ok": r.category_ok,
                            "citation_ok": r.citation_ok,
                            "escalation_ok": r.escalation_ok,
                            "actual_category": r.actual_category,
                            "actual_citations": r.actual_citations,
                            "confidence": r.confidence,
                        }
                        for r in results
                    ],
                },
                indent=2,
            )
        )
    else:
        print_report(results, metrics)

    # Non-zero exit if ANY metric is below its threshold -- this is the CI gate.
    failed = [
        name for name, value in metrics.items() if value < THRESHOLDS[name]
    ]
    # Both summary lines go to stderr in --json mode, so stdout stays pure
    # JSON. Without this the CI artifact is unparseable: the report is written
    # with `> eval-results.json`, and a trailing human-readable line makes the
    # whole file invalid.
    summary_stream = sys.stderr if args.json else sys.stdout

    if failed:
        print(
            f"\nEVAL FAILED: below threshold -> {', '.join(failed)}",
            file=sys.stderr,
        )
        return 1

    print("\nEVAL PASSED: all metrics at or above threshold.", file=summary_stream)
    return 0


if __name__ == "__main__":
    sys.exit(main())
