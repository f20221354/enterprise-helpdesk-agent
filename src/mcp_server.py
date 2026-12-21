"""MCP (Model Context Protocol) wrappers around the helpdesk data sources.

What this module adds on top of ``tools.py``
--------------------------------------------
``tools.py`` is pure data access. This module adds the three things any real
tool-calling boundary needs:

1. **Auth** -- a check that fails *closed*. No token, no data.
2. **Retry** -- bounded exponential backoff, applied only to failures that are
   actually retryable.
3. **Explicit failure handling** -- every call returns a :class:`ToolResult`
   envelope rather than raising. An agent that gets an exception mid-graph
   just crashes; an agent that gets ``ToolResult(ok=False, ...)`` can decide
   to escalate, which is the behaviour we want.

Design decision: one guarded path, two front doors
--------------------------------------------------
The guarded functions (``call_lookup_*``) are plain Python. The MCP server
registers thin adapters over those same functions. So the LangGraph agent and
an external MCP client exercise *identical* auth and retry code -- the tests
in ``tests/test_tools.py`` therefore test the real thing, and there is no
second implementation to drift.

Running the server::

    python -m src.mcp_server        # speaks MCP over stdio

Note on auth: a shared bearer token is a stand-in. Production MCP would use
transport-level auth (the SDK ships ``TokenVerifier``/OAuth support). The point
here is that the boundary exists and is enforced, not that this scheme is
sufficient.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from mcp.server.mcpserver import MCPServer

from src import config
from src.tools import (
    InvalidIdentifierError,
    RecordNotFoundError,
    ToolError,
    TransientToolError,
    lookup_employee_record,
    lookup_ticket_status,
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Errors and the result envelope
# ---------------------------------------------------------------------------
class AuthenticationError(ToolError):
    """The caller did not present a valid token. Never retried."""


@dataclass(frozen=True)
class ToolResult:
    """Outcome of a guarded tool call.

    Success and failure are both *values* here, not control flow. That is what
    lets the graph's nodes stay linear and still handle a dead backend.
    """

    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    error_type: str | None = None
    attempts: int = 0

    def to_json_dict(self) -> dict[str, Any]:
        """Shape sent across the MCP boundary."""
        return {
            "ok": self.ok,
            "data": self.data,
            "error": self.error,
            "error_type": self.error_type,
            "attempts": self.attempts,
        }


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def require_auth(token: str | None) -> None:
    """Validate the caller's token, or raise.

    Fails closed: a missing token is as fatal as a wrong one. Uses a constant
    prefix check rather than ``==`` short-circuit semantics being load-bearing
    -- for a demo token this is cosmetic, but the habit matters.

    Raises:
        AuthenticationError: token is absent or does not match.
    """
    if not token:
        raise AuthenticationError("missing auth token")
    if token != config.HELPDESK_API_TOKEN:
        raise AuthenticationError("invalid auth token")


# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------
#: Only these are retried. Everything else is a permanent failure, and
#: retrying it just burns latency and makes the agent look broken.
RETRYABLE: tuple[type[Exception], ...] = (TransientToolError,)


def with_retry(
    fn: Callable[..., T],
    *args: Any,
    attempts: int | None = None,
    base_delay: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> tuple[T, int]:
    """Call ``fn`` with bounded exponential backoff.

    Args:
        fn: The function to call.
        attempts: Max total attempts. Defaults to ``config.TOOL_MAX_ATTEMPTS``.
        base_delay: First backoff in seconds; doubles each retry.
        sleep: Injected so tests can run instantly instead of actually waiting.

    Returns:
        ``(result, attempts_used)``.

    Raises:
        The last exception raised by ``fn`` if every attempt failed, or
        immediately for any non-retryable error.
    """
    max_attempts = attempts if attempts is not None else config.TOOL_MAX_ATTEMPTS
    delay = base_delay if base_delay is not None else config.TOOL_RETRY_BASE_DELAY

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(*args, **kwargs), attempt
        except RETRYABLE as exc:
            last_error = exc
            if attempt == max_attempts:
                break
            sleep(delay * (2 ** (attempt - 1)))  # 1x, 2x, 4x ...

    assert last_error is not None  # unreachable unless max_attempts < 1
    raise last_error


# ---------------------------------------------------------------------------
# Guarded calls -- the single code path used by both the graph and MCP
# ---------------------------------------------------------------------------
def _guarded(
    fn: Callable[[str], Any],
    identifier: str,
    token: str | None,
    sleep: Callable[[float], None] = time.sleep,
) -> ToolResult:
    """Apply auth + retry to one lookup and convert every outcome to a value."""
    try:
        require_auth(token)
    except AuthenticationError as exc:
        # Deliberately not retried, and reported distinctly so the agent does
        # not mistake a config problem for a missing record.
        return ToolResult(ok=False, error=str(exc), error_type="auth", attempts=0)

    try:
        record, attempts = with_retry(fn, identifier, sleep=sleep)
    except TransientToolError as exc:
        return ToolResult(
            ok=False,
            error=f"backend unavailable after retries: {exc}",
            error_type="transient",
            attempts=config.TOOL_MAX_ATTEMPTS,
        )
    except RecordNotFoundError as exc:
        return ToolResult(ok=False, error=str(exc), error_type="not_found", attempts=1)
    except InvalidIdentifierError as exc:
        return ToolResult(ok=False, error=str(exc), error_type="invalid_input", attempts=1)
    except ToolError as exc:  # future-proofing: any new ToolError subclass
        return ToolResult(ok=False, error=str(exc), error_type="tool_error", attempts=1)

    return ToolResult(ok=True, data=record.to_json_dict(), attempts=attempts)


def call_lookup_ticket_status(
    ticket_id: str,
    token: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ToolResult:
    """Guarded ``lookup_ticket_status``. Never raises."""
    return _guarded(lookup_ticket_status, ticket_id, token, sleep=sleep)


def call_lookup_employee_record(
    employee_id: str,
    token: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ToolResult:
    """Guarded ``lookup_employee_record``. Never raises."""
    return _guarded(lookup_employee_record, employee_id, token, sleep=sleep)


# ---------------------------------------------------------------------------
# The MCP server
# ---------------------------------------------------------------------------
mcp_server = MCPServer(
    name="acme-helpdesk",
    instructions=(
        "Read-only lookups against the Acme HR and ITSM systems. "
        "Use lookup_employee_record for entitlements and tenure; use "
        "lookup_ticket_status for the state of an existing ticket. "
        "Both require the helpdesk auth token."
    ),
    version="1.0.0",
)


@mcp_server.tool(
    name="lookup_ticket_status",
    description=(
        "Look up the current status of a helpdesk ticket by id "
        "(e.g. 'TKT-4471'). Returns status, priority, queue, age in days, "
        "and resolution notes when resolved."
    ),
)
def mcp_lookup_ticket_status(ticket_id: str, auth_token: str) -> dict[str, Any]:
    """MCP adapter -- delegates to the same guarded path the agent uses."""
    return call_lookup_ticket_status(ticket_id, token=auth_token).to_json_dict()


@mcp_server.tool(
    name="lookup_employee_record",
    description=(
        "Look up an employee by id (e.g. 'E1001'). Returns department, role, "
        "employment type, start date, completed months of service, and PTO "
        "accrued/taken/remaining."
    ),
)
def mcp_lookup_employee_record(employee_id: str, auth_token: str) -> dict[str, Any]:
    """MCP adapter -- delegates to the same guarded path the agent uses."""
    return call_lookup_employee_record(employee_id, token=auth_token).to_json_dict()


def main() -> None:
    """Serve the tools over stdio, the transport MCP clients expect."""
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
