"""Optional Claude drafting path.

Why this is optional
--------------------
The agent must be able to run in CI, on a laptop with no API key, and inside a
golden-dataset eval that is expected to produce the *same* numbers twice. A
live model call satisfies none of those. So the LLM is an enhancement layer:
when a key is present it writes a better-worded reply, and when it is absent
(or the call fails) the deterministic template drafter in ``graph.py`` takes
over. The agent's *decisions* -- category, retrieval, escalation -- never
depend on the model, which is what keeps the eval meaningful.

This module never raises. A failed model call returns ``None`` and the caller
falls back. An agent that 500s because a vendor had a bad minute is a worse
agent than one that sends a slightly stiffer reply.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from src import config

logger = logging.getLogger(__name__)


# The system prompt is the grounding contract. Every constraint here exists to
# stop the single failure mode that matters for a helpdesk bot: answering from
# the model's own knowledge of "typical" HR policy instead of from Acme's.
SYSTEM_PROMPT = """\
You are an enterprise helpdesk assistant for Acme Corp.

Rules, in order of priority:
1. Answer ONLY from the policy excerpts provided in the user message. They are
   the sole source of truth. Your own knowledge of what companies usually do is
   not relevant and must not appear in the answer.
2. If the excerpts do not contain the answer, say so plainly and state that you
   are referring the request to a human. Do not guess, and do not fill a gap
   with a plausible-sounding rule.
3. Cite the source filename of every policy you rely on, inline, like
   [paid_time_off.md].
4. If employee or ticket data is supplied, use the exact values given. Never
   invent a balance, a date, or a ticket status.
5. Be brief and direct: a short greeting, the answer, the next step. No filler,
   no apologising, no restating the question back.
"""


def _format_chunks(chunks: Sequence[dict[str, Any]]) -> str:
    """Render retrieved chunks with their source, so the model can cite them."""
    parts = []
    for chunk in chunks:
        parts.append(
            f"--- source: {chunk['source']} (section: {chunk['heading']}) ---\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(parts)


def _format_facts(facts: dict[str, Any]) -> str:
    """Render tool-derived facts, or a clear statement that there are none."""
    if not facts:
        return "(no employee or ticket records were looked up for this request)"
    lines = []
    for key, value in sorted(facts.items()):
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


def draft_with_llm(
    request_text: str,
    category_label: str,
    chunks: Sequence[dict[str, Any]],
    tool_facts: dict[str, Any],
) -> str | None:
    """Ask Claude to draft a grounded reply.

    Returns:
        The drafted reply, or ``None`` if the LLM path is disabled, the SDK is
        missing, or the call failed for any reason. ``None`` always means
        "fall back to the deterministic drafter".
    """
    if not config.llm_enabled():
        return None

    try:
        # Imported lazily so the package is not required when running the
        # deterministic path (and so an import error degrades, not crashes).
        import anthropic
    except ImportError:
        logger.warning("anthropic SDK not installed; using deterministic drafter")
        return None

    user_message = (
        f"Request category: {category_label}\n\n"
        f"Employee request:\n{request_text}\n\n"
        f"Known facts from internal systems:\n{_format_facts(tool_facts)}\n\n"
        f"Policy excerpts:\n{_format_chunks(chunks)}\n\n"
        f"Draft the reply to the employee now."
    )

    try:
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        response = client.messages.create(
            model=config.MODEL_NAME,
            max_tokens=config.MODEL_MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
    except Exception as exc:  # noqa: BLE001 -- degrade on *any* vendor failure
        logger.warning("model call failed (%s); using deterministic drafter", exc)
        return None

    # Concatenate text blocks; a text-only response is normally a single block.
    text = "".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    ).strip()

    return text or None
