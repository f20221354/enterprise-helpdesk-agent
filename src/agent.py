"""Agent entrypoint: a clean function boundary plus a small CLI.

``run_agent()`` is the only thing the rest of the world needs. The eval
harness, the tests, the CLI, and the HTTP handler all go through it, so there
is exactly one place where initial state is constructed. That matters more
than it looks: a graph whose entry state is built differently in four places
will eventually behave differently in four places.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any

from src import config
from src.graph import HelpdeskState, build_graph

# The compiled graph is cached. Compilation is cheap, but the first retrieval
# loads the ONNX embedding model, so reusing one instance across a 15-case
# eval run is the difference between seconds and minutes.
_app: Any = None


def get_app() -> Any:
    """Return the compiled graph, building it once per process."""
    global _app
    if _app is None:
        _app = build_graph()
    return _app


def run_agent(
    request_text: str,
    requester_id: str | None = None,
    request_id: str | None = None,
    allow_llm: bool = True,
) -> HelpdeskState:
    """Run one helpdesk request end to end.

    Args:
        request_text: What the employee wrote.
        requester_id: Their employee id (e.g. ``"E1001"``), when known. Supplying
            it lets the agent look up entitlements and answer "how many days do
            I have left" with a real number instead of only the general rule.
        request_id: Correlation id. Generated when omitted.
        allow_llm: Whether this request may use a real model. The public
            deployment passes ``False`` for unauthenticated callers, so a
            shared demo link costs nothing while an authenticated request
            still gets a model-written reply.

    Returns:
        The final :class:`~src.graph.HelpdeskState`, including ``status``
        (``"answered"`` or ``"escalated"``), the ``draft``, its ``citations``,
        the ``confidence``, and a full ``trace`` of the path taken.
    """
    initial: HelpdeskState = {
        "request_id": request_id or f"REQ-{uuid.uuid4().hex[:8].upper()}",
        "requester_id": requester_id,
        "request_text": request_text,
        "allow_llm": allow_llm,
        "trace": [],
    }
    return get_app().invoke(initial)


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------
def format_result(state: HelpdeskState, show_trace: bool = False) -> str:
    """Render a finished run for a terminal reader."""
    lines: list[str] = []
    status = state.get("status", "unknown")
    badge = "ANSWERED" if status == "answered" else "ESCALATED"

    lines.append("=" * 72)
    lines.append(f"[{badge}]  {state.get('request_id')}")
    lines.append("=" * 72)
    lines.append(f"Request:    {state['request_text']}")
    lines.append(
        f"Category:   {state.get('category')} "
        f"(confidence {state.get('category_confidence', 0.0):.2f})"
    )
    lines.append(f"Confidence: {state.get('confidence', 0.0):.2f}")

    if status == "answered":
        lines.append(f"Citations:  {', '.join(state.get('citations', [])) or 'none'}")
        lines.append(f"Drafted by: {state.get('drafted_by', 'n/a')}")
        lines.append("")
        lines.append("--- Reply ---")
        lines.append(state.get("draft", ""))
    else:
        lines.append(f"Queue:      {state.get('escalation_queue')}")
        lines.append("")
        lines.append("--- Escalation ---")
        lines.append(state.get("escalation_reason", ""))
        if state.get("retrieved"):
            lines.append("")
            lines.append("Context gathered for the human reviewer:")
            for chunk in state["retrieved"][:3]:
                lines.append(
                    f"  - {chunk['source']} > {chunk['heading']} "
                    f"(similarity {chunk['similarity']:.2f})"
                )

    if show_trace:
        lines.append("")
        lines.append("--- Trace ---")
        for step in state.get("trace", []):
            lines.append(f"  {step}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demo set -- one request per interesting path through the graph
# ---------------------------------------------------------------------------
DEMO_REQUESTS: list[tuple[str, str | None]] = [
    ("How many weeks of parental leave am I entitled to?", "E1001"),
    ("I'm locked out of my account after too many password attempts.", None),
    ("How many PTO days do I have left this year?", "E1001"),
    ("I clicked a link in a suspicious email and entered my password.", None),
    ("Can you check what's happening with TKT-4471?", "E1001"),
    ("What's the status of TKT-9999?", None),  # missing data -> escalate
    ("Can I bring my dog to the office?", None),  # no policy -> escalate
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Acme helpdesk agent over a request.",
    )
    parser.add_argument("request", nargs="?", help="the employee's request text")
    parser.add_argument(
        "--requester", "-r", default=None, help="employee id, e.g. E1001"
    )
    parser.add_argument(
        "--trace", "-t", action="store_true", help="print the graph path taken"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit the final state as JSON"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="run a built-in set covering every path through the graph",
    )
    args = parser.parse_args(argv)

    if not args.demo and not args.request:
        parser.error("provide a request, or use --demo")

    requests = DEMO_REQUESTS if args.demo else [(args.request, args.requester)]

    for text, requester in requests:
        state = run_agent(text, requester_id=requester)
        if args.json:
            print(json.dumps(state, indent=2, default=str))
        else:
            print(format_result(state, show_trace=args.trace))
            print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
