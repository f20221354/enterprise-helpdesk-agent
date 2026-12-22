"""Central configuration for the helpdesk agent.

Design decision
---------------
Every tunable lives here rather than being scattered across modules. There are
two reasons, and both come up in code review:

1. The model name is a *single constant* (``MODEL_NAME``). Swapping models is a
   one-line change, not a grep-and-replace.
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
# THE single model constant. Change this one line to swap models.
# Haiku is the small/cheap tier of the Claude 5 family -- the right default for
# a drafting task that is heavily constrained by retrieved context.
MODEL_NAME: Final[str] = os.environ.get("HELPDESK_MODEL", "claude-haiku-5-5")

# Cap the drafted reply. Grounded helpdesk replies are short by nature; a low
# cap is also a cheap guard against the model rambling past its evidence.
MODEL_MAX_TOKENS: Final[int] = 600

# The LLM path is strictly optional. With no key the agent uses a deterministic
# template drafter, which is why tests and the eval harness need no secrets.
ANTHROPIC_API_KEY: Final[str | None] = os.environ.get("ANTHROPIC_API_KEY") or None

# Hard off-switch, independent of the key. CI sets this to "1" so that a key
# leaking into the environment can never make the eval non-deterministic.
FORCE_DETERMINISTIC: Final[bool] = os.environ.get("HELPDESK_DETERMINISTIC") == "1"


def llm_enabled() -> bool:
    """True when the agent should call the real model.

    Checked at call time (not import time) so tests can monkeypatch the
    environment without having to reload the module.
    """
    if os.environ.get("HELPDESK_DETERMINISTIC") == "1":
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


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
