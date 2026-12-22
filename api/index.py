"""HTTP entrypoint for serverless deployment (Vercel Python runtime).

Vercel's Python runtime looks for a ``BaseHTTPRequestHandler`` subclass named
``handler`` in this file and routes requests to it.

Design decisions
----------------
* **No web framework.** FastAPI or Flask would each be a new dependency for
  what is genuinely two routes. The standard library's handler is enough, and
  an unnecessary dependency in a function bundle that is already large (Chroma
  + ONNX + the MiniLM model) is a cost with no return.

* **Read-only at request time.** A serverless filesystem is ephemeral, so the
  Chroma index is built *ahead of* deployment and shipped with the bundle.
  This process only ever queries it. ``HELPDESK_CHROMA_DIR`` points at the
  bundled copy. Updating a policy therefore means a redeploy, which is the
  honest trade for not running a database.

* **The agent is loaded lazily and cached.** Importing it pulls in the ONNX
  embedder, which is the expensive part of a cold start. Keeping it out of
  module import means the process starts fast, and because Vercel's Fluid
  Compute reuses instances across requests, the cost is paid once per instance
  rather than once per request.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

# The function's working directory is not guaranteed to be the repo root, so
# make `src` importable explicitly rather than relying on it.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: The only writable directory in a Vercel function. Everything the runtime
#: needs to write has to live under here.
WRITABLE_ROOT = Path(os.environ.get("HELPDESK_WRITABLE_ROOT", "/tmp"))


def _prepare_writable_index() -> None:
    """Copy the bundled Chroma index somewhere writable, once per instance.

    Why this is necessary, and why it is *here* rather than in ``src/``:

    Chroma's ``PersistentClient`` opens its SQLite database read-write even
    when every query is a read -- it writes WAL files and runs migrations on
    connect. The deployment bundle (``/var/task``) is read-only, so pointing
    Chroma at the shipped index fails with "attempt to write a readonly
    database". Copying the index to /tmp first is the fix.

    The copy is cheap (the index is well under a megabyte) and happens once
    per instance, not per request, because module import is amortised across
    every request that instance serves.

    This is a deployment concern, not an agent concern, so it lives at the
    serverless boundary. Nothing in ``src/`` knows or cares; locally the
    index is simply used where it sits.
    """
    bundled = REPO_ROOT / ".chroma"
    working = WRITABLE_ROOT / "chroma"

    # Only copy when there is a bundled index and we have not already copied
    # it on this instance.
    if bundled.exists() and not working.exists():
        shutil.copytree(bundled, working)

    if working.exists():
        # src.config reads this at import time, so it must be set before any
        # `from src import ...` runs. All such imports below are deliberately
        # deferred into functions for exactly this reason.
        os.environ["HELPDESK_CHROMA_DIR"] = str(working)


# Runs at module import: once per instance, before any src import.
_prepare_writable_index()

#: Cap on request body size. The agent takes a short help request; anything
#: larger is a mistake or an attack, and reading it would just waste memory.
MAX_BODY_BYTES = 8 * 1024

#: Optional shared secret. When set, callers must send
#: ``Authorization: Bearer <token>``. Unset means the endpoint is open, which
#: is fine for a local demo and not fine for a public deployment.
HTTP_TOKEN = os.environ.get("HELPDESK_HTTP_TOKEN")

# Cached across invocations on a warm instance.
_run_agent: Any = None


def _get_run_agent() -> Any:
    """Import and cache the agent on first use."""
    global _run_agent
    if _run_agent is None:
        from src.agent import run_agent

        _run_agent = run_agent
    return _run_agent


def _public_state(state: dict[str, Any]) -> dict[str, Any]:
    """Project the internal graph state onto a stable API response.

    Returning the raw state would leak internals (full chunk text, scoring
    weights) and would couple every client to the shape of ``HelpdeskState``.
    This picks the fields a caller actually needs.
    """
    escalated = state.get("status") == "escalated"
    return {
        "request_id": state.get("request_id"),
        "status": state.get("status"),
        "category": state.get("category"),
        "confidence": state.get("confidence"),
        # The reply is omitted entirely when escalating, so a client cannot
        # accidentally show a draft the agent decided was not safe to send.
        "reply": None if escalated else state.get("draft"),
        "citations": state.get("citations", []),
        "escalation": (
            {
                "reason": state.get("escalation_reason"),
                "queue": state.get("escalation_queue"),
            }
            if escalated
            else None
        ),
        "sources": [
            {
                "source": chunk["source"],
                "heading": chunk["heading"],
                "similarity": chunk["similarity"],
            }
            for chunk in state.get("retrieved", [])
        ],
        "trace": state.get("trace", []),
    }


class handler(BaseHTTPRequestHandler):  # noqa: N801 -- Vercel requires this name
    """Two routes: ``GET /`` for health, ``POST /`` to ask the agent."""

    # -- helpers ----------------------------------------------------------
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorised(self) -> bool:
        if not HTTP_TOKEN:
            return True
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {HTTP_TOKEN}"

    def log_message(self, fmt: str, *args: Any) -> None:
        """Log to stderr so entries land in the platform's logs, not stdout."""
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # -- routes -----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 -- stdlib naming
        """Health check. Reports whether the index is actually present.

        A deployment whose bundled index is missing would otherwise look
        healthy and escalate every single request, which is a confusing way to
        discover a build problem.
        """
        from src import config

        index_dir = config.CHROMA_DIR

        # Report where the embedding model is expected and whether it is
        # actually there. Both of this deployment's real failures were
        # filesystem problems (a read-only index, then a full /tmp), and
        # neither was visible from outside -- every request just 500'd. A
        # health check that only says "ok" is not worth having.
        onnx_dir = config.ONNX_MODEL_DIR
        onnx_present = False
        if onnx_dir is not None:
            onnx_present = (onnx_dir / "all-MiniLM-L6-v2" / "onnx" / "model.onnx").exists()

        self._send_json(
            200,
            {
                "service": "acme-helpdesk-agent",
                "status": "ok",
                "llm_providers": config.llm_providers() or ["(none - deterministic)"],
                "llm_requires_token": bool(HTTP_TOKEN),
                "index_path": str(index_dir),
                "index_present": index_dir.exists(),
                "onnx_model_dir": str(onnx_dir) if onnx_dir else "(chroma default)",
                "onnx_model_present": onnx_present,
                "usage": "POST with {\"request\": \"...\", \"requester_id\": \"E1001\"}",
            },
        )

    def do_POST(self) -> None:  # noqa: N802 -- stdlib naming
        # NOTE: the token gates the *model*, not the endpoint.
        #
        # This deployment is deliberately open so the URL can be shared: an
        # anonymous caller gets the full agent running its deterministic
        # drafter, which exercises the graph, RAG, citations and escalation
        # and costs nothing but compute. A caller presenting the token
        # additionally gets a model-written reply.
        #
        # Rejecting anonymous callers outright would make the link
        # unshareable; letting them spend an API quota would make it a
        # liability. Gating the expensive part is the only option that is
        # both shareable and safe.
        allow_llm = self._authorised()

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send_json(400, {"error": "invalid Content-Length"})
            return

        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "request body too large"})
            return

        raw = self.rfile.read(length) if length else b""

        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "body must be valid JSON"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "body must be a JSON object"})
            return

        request_text = (payload.get("request") or "").strip()
        if not request_text:
            self._send_json(400, {"error": "field 'request' is required"})
            return

        try:
            state = _get_run_agent()(
                request_text,
                requester_id=payload.get("requester_id"),
                allow_llm=allow_llm,
            )
        except Exception:  # noqa: BLE001 -- never leak a stack trace to callers
            traceback.print_exc(file=sys.stderr)
            self._send_json(500, {"error": "agent failed; see server logs"})
            return

        self._send_json(200, _public_state(dict(state)))
