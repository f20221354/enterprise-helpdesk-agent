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

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Sequence

from src import config

logger = logging.getLogger(__name__)


# The system prompt is the grounding contract. Every constraint here exists to
# stop the single failure mode that matters for a helpdesk bot: answering from
# the model's own knowledge of "typical" HR policy instead of from Acme's.
#: Sent on every outbound model call. Generic on purpose -- it goes to a third
#: party, so it identifies the software and nothing about its operator.
USER_AGENT = "acme-helpdesk-agent/1.0"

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


def _build_user_message(
    request_text: str,
    category_label: str,
    chunks: Sequence[dict[str, Any]],
    tool_facts: dict[str, Any],
) -> str:
    """The prompt body, identical across providers."""
    return (
        f"Request category: {category_label}\n\n"
        f"Employee request:\n{request_text}\n\n"
        f"Known facts from internal systems:\n{_format_facts(tool_facts)}\n\n"
        f"Policy excerpts:\n{_format_chunks(chunks)}\n\n"
        f"Draft the reply to the employee now."
    )


def _draft_openai_compatible(provider: str, user_message: str) -> str | None:
    """Draft via an OpenAI-style ``/chat/completions`` endpoint.

    Serves both Groq and OpenRouter, which speak the same dialect. Written
    against ``urllib`` from the standard library rather than pulling in an SDK:
    this is one POST with a JSON body, and the function bundle is already
    large enough that a dependency earning its place matters.

    Raises on failure -- the caller decides whether to try the next provider.
    """
    url = config.PROVIDER_CHAT_URLS[provider]
    api_key = os.environ[config.PROVIDER_KEY_ENV[provider]]

    payload = json.dumps(
        {
            "model": config.model_for(provider),
            "max_tokens": config.MODEL_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            # Not optional. Groq sits behind Cloudflare, which rejects
            # urllib's default "Python-urllib/3.x" agent with HTTP 403 and
            # body "error code: 1010" -- a fingerprint block, not an auth
            # failure, so it looks exactly like a bad key and is maddening to
            # diagnose. Any ordinary agent string gets through. Deliberately
            # generic: a user agent is sent to a third party, so it carries
            # nothing about who is running this.
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=config.LLM_TIMEOUT_SECONDS) as response:
        body = json.loads(response.read().decode("utf-8"))

    choices = body.get("choices") or []
    if not choices:
        raise ValueError(f"{provider} returned no choices")

    return (choices[0].get("message", {}).get("content") or "").strip() or None


def _draft_anthropic(user_message: str) -> str | None:
    """Draft via Anthropic's SDK. Raises on failure."""
    import anthropic  # lazy: not needed unless this provider is actually used

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model=config.model_for("anthropic"),
        max_tokens=config.MODEL_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    # Concatenate text blocks; a text-only response is normally a single block.
    return "".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    ).strip() or None


def draft_with_llm(
    request_text: str,
    category_label: str,
    chunks: Sequence[dict[str, Any]],
    tool_facts: dict[str, Any],
) -> str | None:
    """Draft a grounded reply, trying each configured provider in turn.

    The chain exists because free tiers run out. When the first provider
    returns a rate-limit or quota error, the next one is tried; when every
    provider fails, the result is ``None`` and the deterministic drafter takes
    over. So the agent has three levels of degradation and never fails a
    request because of a model: preferred provider, backup provider, template.

    Returns:
        The drafted reply, or ``None`` meaning "fall back to the deterministic
        drafter". This function never raises.
    """
    providers = config.llm_providers()
    if not providers:
        return None

    user_message = _build_user_message(
        request_text, category_label, chunks, tool_facts
    )

    for provider in providers:
        try:
            if provider in config.PROVIDER_CHAT_URLS:
                text = _draft_openai_compatible(provider, user_message)
            elif provider == "anthropic":
                text = _draft_anthropic(user_message)
            else:
                logger.warning("unknown provider %r; skipping", provider)
                continue

            if text:
                logger.info("drafted by %s", provider)
                return text

            logger.warning("%s returned an empty draft; trying next", provider)

        except Exception as exc:  # noqa: BLE001 -- any failure means "next"
            # Deliberately broad: a quota error, a 500, a DNS failure and a
            # malformed response should all have the same consequence.
            logger.warning("%s failed (%s); trying next provider", provider, exc)

    logger.warning("every provider failed; using deterministic drafter")
    return None
