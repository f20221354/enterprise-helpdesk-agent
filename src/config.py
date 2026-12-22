"""Central configuration for the helpdesk agent.

Design decision
---------------
Every tunable lives here rather than being scattered across modules. There are
two reasons, and both come up in code review:

1. The models live in a *single table* (``DEFAULT_MODELS``), one line per
   provider. Swapping models is a one-line change, not a grep-and-replace.
2. The confidence thresholds that decide "answer" vs. "escalate" are policy,
   not logic. Keeping them in one place means you can tune the agent's
   risk appetite without touching the graph.

Nothing here reads the network. ``load_dotenv`` only populates os.environ from
a local .env file if one exists.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final, Literal, get_args

from dotenv import load_dotenv

# Load .env (if present) exactly once, at import time. Safe to call when the
# file is missing -- it is a no-op.
load_dotenv()


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Resolved relative to the repo root so the agent works no matter which
# directory you invoke it from. __file__ -> src/config.py -> parents[1] is root.
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
# Overridable so a read-only, build-time-generated index can be mounted
# elsewhere (e.g. bundled into a serverless deployment where the working
# directory is not writable at request time).
CHROMA_DIR: Final[Path] = Path(
    os.environ.get("HELPDESK_CHROMA_DIR", str(PROJECT_ROOT / ".chroma"))
)
COLLECTION_NAME: Final[str] = "helpdesk_policies"

# Where Chroma caches the downloaded ONNX embedding model.
#
# Chroma hardcodes this to ``Path.home()/.cache/chroma/onnx_models``, which
# breaks on a serverless host where $HOME is read-only: the first embed call
# either raises a permission error or silently re-downloads 86MB. Pointing it
# at a writable directory (e.g. /tmp, the only writable path on Vercel) means
# the model is fetched once per instance and reused. Leave unset to keep
# Chroma's default, which is correct on a laptop.
ONNX_MODEL_DIR: Final[Path | None] = (
    Path(os.environ["HELPDESK_ONNX_MODEL_DIR"])
    if os.environ.get("HELPDESK_ONNX_MODEL_DIR")
    else None
)


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
# THE model table. One line per provider -- change a value here to swap models.
# Every default is the small/cheap tier, which is the right choice for a task
# this tightly constrained by retrieved context: the model is only wording an
# answer that retrieval has already determined.
DEFAULT_MODELS: Final[dict[str, str]] = {
    # Model slugs are the most perishable thing in this file: providers retire
    # them without warning, and a retired slug fails as HTTP 404 at request
    # time. That is survivable here -- the chain falls through to the next
    # provider and finally to the deterministic drafter -- but check these
    # against the provider's live /models list before blaming a key.
    "groq": "openai/gpt-oss-20b",
    "openrouter": "google/gemma-4-31b-it:free",
    "anthropic": "claude-haiku-5-5",
}

#: Which environment variable holds each provider's key. A provider with no
#: key is simply skipped, which is what makes the chain below self-configuring.
PROVIDER_KEY_ENV: Final[dict[str, str]] = {
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

#: Groq and OpenRouter both speak the OpenAI chat-completions dialect, which is
#: why supporting them needs no SDK at all -- src/llm.py posts to these with
#: urllib. Anthropic has its own SDK and is handled separately.
PROVIDER_CHAT_URLS: Final[dict[str, str]] = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}

#: Order in which providers are tried. The first one holding a key wins; if it
#: fails for any reason -- rate limit, exhausted free quota, outage -- the next
#: is tried, and if all of them fail the deterministic drafter takes over.
#: Override with HELPDESK_LLM_PROVIDERS="openrouter,groq".
DEFAULT_PROVIDER_ORDER: Final[tuple[str, ...]] = ("groq", "openrouter", "anthropic")


def llm_providers() -> list[str]:
    """The ordered provider chain to attempt, resolved at call time.

    Only providers whose key is actually present are returned, so a half-set
    environment degrades to whatever is usable rather than failing. Resolved
    per call (not at import) so tests can change the environment freely.
    """
    if os.environ.get("HELPDESK_DETERMINISTIC") == "1":
        return []

    configured = os.environ.get("HELPDESK_LLM_PROVIDERS")
    order = (
        [p.strip() for p in configured.split(",") if p.strip()]
        if configured
        else list(DEFAULT_PROVIDER_ORDER)
    )

    return [
        provider
        for provider in order
        if provider in PROVIDER_KEY_ENV
        and os.environ.get(PROVIDER_KEY_ENV[provider])
    ]


def model_for(provider: str) -> str:
    """The model to use for one provider.

    ``HELPDESK_MODEL`` overrides every provider, which is handy for a one-off
    experiment but wrong once the chain has more than one member -- a Groq
    model name is meaningless to OpenRouter. Per-provider overrides
    (``HELPDESK_MODEL_GROQ``) exist for that reason and take precedence.
    """
    specific = os.environ.get(f"HELPDESK_MODEL_{provider.upper()}")
    if specific:
        return specific
    return os.environ.get("HELPDESK_MODEL") or DEFAULT_MODELS.get(provider, "")

# Cap the drafted reply. Grounded helpdesk replies are short by nature; a low
# cap is also a cheap guard against the model rambling past its evidence.
MODEL_MAX_TOKENS: Final[int] = 600

# Per-provider request timeout. Deliberately short: this is a fallback chain,
# and a provider that is hanging is a provider we should give up on so the
# next one (or the deterministic drafter) can answer within the request budget.
LLM_TIMEOUT_SECONDS: Final[float] = 20.0

# The LLM path is strictly optional. With no key the agent uses a deterministic
# template drafter, which is why tests and the eval harness need no secrets.
ANTHROPIC_API_KEY: Final[str | None] = os.environ.get("ANTHROPIC_API_KEY") or None

# Hard off-switch, independent of the key. CI sets this to "1" so that a key
# leaking into the environment can never make the eval non-deterministic.
FORCE_DETERMINISTIC: Final[bool] = os.environ.get("HELPDESK_DETERMINISTIC") == "1"


def llm_enabled() -> bool:
    """True when at least one provider in the chain is usable.

    Checked at call time (not import time) so tests can monkeypatch the
    environment without having to reload the module.
    """
    return bool(llm_providers())


# ---------------------------------------------------------------------------
# Retrieval configuration
# ---------------------------------------------------------------------------
# Number of chunks pulled from Chroma per request. Small on purpose: a helpdesk
# answer that needs more than ~4 policy excerpts is a sign it should be a
# human's call anyway.
RETRIEVAL_TOP_K: Final[int] = 4

# Chunking. We chunk on markdown headings (see ingest.py) rather than a fixed
# character window, but these bound the result so one giant section cannot
# swamp the context.
MAX_CHUNK_CHARS: Final[int] = 1200
CHUNK_OVERLAP_CHARS: Final[int] = 120

# Hybrid retrieval: chunks whose metadata category matches the classifier's
# verdict get their score multiplied by (1 + this). Pure cosine similarity
# throws away a signal we already computed -- e.g. "my laptop was stolen"
# embeds closest to the hardware policy's "Damaged, lost, or stolen equipment"
# section, even though the classifier correctly called it a security incident.
# Kept small so it re-orders near-ties without overriding a clear semantic win.
CATEGORY_PRIOR_BOOST: Final[float] = 0.15


# ---------------------------------------------------------------------------
# Confidence thresholds -- the escalation policy
# ---------------------------------------------------------------------------
# Below this, the classifier is not sure enough what kind of request this is.
MIN_CATEGORY_CONFIDENCE: Final[float] = 0.35

# Cosine similarity floor for "this policy chunk is actually relevant". Below
# it we treat the corpus as having no answer -> escalate rather than guess.
MIN_RETRIEVAL_SIMILARITY: Final[float] = 0.25

# Final gate after self_check. The blended score must clear this to auto-answer.
MIN_ANSWER_CONFIDENCE: Final[float] = 0.45

# How the final confidence is blended. Retrieval is weighted highest because a
# grounded answer lives or dies on whether we found the right policy.
WEIGHT_CATEGORY: Final[float] = 0.35
WEIGHT_RETRIEVAL: Final[float] = 0.65

# Each failed self-check multiplies confidence by this. Two failures roughly
# halve it, which reliably drops a borderline case under the answer threshold.
SELF_CHECK_PENALTY: Final[float] = 0.6


# ---------------------------------------------------------------------------
# Request taxonomy
# ---------------------------------------------------------------------------
# Literal (not a bare str) so mypy/pyright catch typos in category names, and
# so get_args() below can enumerate them without a second source of truth.
Category = Literal[
    "it_access",
    "it_hardware",
    "hr_leave",
    "hr_payroll",
    "security_incident",
    "unknown",
]

#: Every category except the ``unknown`` sentinel.
KNOWN_CATEGORIES: Final[tuple[str, ...]] = tuple(
    c for c in get_args(Category) if c != "unknown"
)

#: Human-readable labels, used in drafted replies and escalation tickets.
CATEGORY_LABELS: Final[dict[str, str]] = {
    "it_access": "IT - Access & Accounts",
    "it_hardware": "IT - Hardware & Equipment",
    "hr_leave": "HR - Leave & Time Off",
    "hr_payroll": "HR - Payroll & Expenses",
    "security_incident": "Security Incident",
    "unknown": "Unclassified",
}

#: Which human queue an escalation goes to. In a real deployment this would be
#: a routing table loaded from config; hard-coding it keeps the demo honest
#: about the fact that escalation needs a *destination*, not just a flag.
ESCALATION_QUEUES: Final[dict[str, str]] = {
    "it_access": "helpdesk-it-tier2",
    "it_hardware": "helpdesk-it-tier2",
    "hr_leave": "hr-people-ops",
    "hr_payroll": "hr-payroll",
    "security_incident": "security-oncall",
    "unknown": "helpdesk-triage",
}


# ---------------------------------------------------------------------------
# Tool / MCP configuration
# ---------------------------------------------------------------------------
# Static shared secret standing in for real service auth. The point of the demo
# is that the tool layer *has* an auth boundary and fails closed without it,
# not that this particular scheme is production-grade.
HELPDESK_API_TOKEN: Final[str] = os.environ.get(
    "HELPDESK_API_TOKEN", "local-dev-token"
)

# Retry policy for the backing "data sources".
TOOL_MAX_ATTEMPTS: Final[int] = 3
TOOL_RETRY_BASE_DELAY: Final[float] = 0.05  # seconds; doubles each attempt
