"""Typed, in-process data-source functions backing the helpdesk agent.

This module is deliberately boring: it is the "backend" the agent queries for
facts that are *not* in the policy corpus. Policies tell you the rule ("you
accrue 25 PTO days a year"); these lookups tell you the employee's actual
situation ("you have 6.5 days left").

Design decisions
----------------
* **Separation of concerns.** This file holds pure data access and knows
  nothing about MCP, auth, or retries. ``mcp_server.py`` layers those on top.
  That split means the retry/auth behaviour is unit-testable without standing
  up a server, and the data layer is unit-testable without any transport.

* **Exceptions, not ``None``, for failures.** A missing record and a flaky
  backend are different problems that deserve different handling: one is a
  permanent "no such thing", the other is worth retrying. Encoding that in the
  type system (two exception classes) is what lets the retry wrapper be
  correct rather than guessing.

* **A frozen reference date.** Anything that computes tenure or balances uses
  ``REFERENCE_DATE`` rather than ``date.today()``. A golden-dataset eval that
  silently changes its expected answers overnight is worse than no eval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
#: All date arithmetic is relative to this frozen "today". Swap for
#: ``date.today()`` in a real deployment; keep it frozen for reproducible evals.
REFERENCE_DATE: date = date(2026, 12, 21)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class ToolError(Exception):
    """Base class for every failure this module raises."""


class RecordNotFoundError(ToolError):
    """The identifier is well-formed but no such record exists.

    Permanent: retrying will not help. The agent treats this as "data is
    missing" and escalates rather than inventing a plausible record.
    """


class TransientToolError(ToolError):
    """The backend failed in a way that may succeed on another attempt.

    Stands in for a timeout, a 503, or a dropped connection. The retry wrapper
    in ``mcp_server.py`` catches exactly this type.
    """


class InvalidIdentifierError(ToolError):
    """The identifier is malformed (wrong prefix/shape).

    Permanent, and distinct from "not found" so the caller can tell a typo
    from a genuine gap in the data.
    """


# ---------------------------------------------------------------------------
# Record types
# ---------------------------------------------------------------------------
EmploymentType = Literal["full_time", "part_time", "contractor"]
TicketStatus = Literal["open", "in_progress", "waiting_on_requester", "resolved", "closed"]


@dataclass(frozen=True)
class EmployeeRecord:
    """A single employee as the HR system sees them."""

    employee_id: str
    full_name: str
    department: str
    role: str
    manager_id: str | None
    employment_type: EmploymentType
    start_date: date
    location: str
    pto_days_accrued: float
    pto_days_taken: float

    @property
    def pto_days_remaining(self) -> float:
        """Derived, not stored -- one source of truth for the balance."""
        return round(self.pto_days_accrued - self.pto_days_taken, 2)

    @property
    def tenure_months(self) -> int:
        """Whole completed months of service as of ``REFERENCE_DATE``."""
        months = (REFERENCE_DATE.year - self.start_date.year) * 12 + (
            REFERENCE_DATE.month - self.start_date.month
        )
        # Not a full month yet if we haven't passed the day-of-month.
        if REFERENCE_DATE.day < self.start_date.day:
            months -= 1
        return max(months, 0)

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize for the MCP boundary.

        ``date`` is not JSON-native, so it is converted explicitly here rather
        than relying on a serializer's default behaviour. The derived
        properties are included because callers want them and should not have
        to recompute the arithmetic.
        """
        data = asdict(self)
        data["start_date"] = self.start_date.isoformat()
        data["pto_days_remaining"] = self.pto_days_remaining
        data["tenure_months"] = self.tenure_months
        return data


@dataclass(frozen=True)
class TicketRecord:
    """A single helpdesk ticket."""

    ticket_id: str
    requester_id: str
    subject: str
    category: str
    status: TicketStatus
    priority: Literal["low", "normal", "high", "urgent"]
    opened_on: date
    last_updated_on: date
    assigned_queue: str
    resolution: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def age_days(self) -> int:
        return (REFERENCE_DATE - self.opened_on).days

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["opened_on"] = self.opened_on.isoformat()
        data["last_updated_on"] = self.last_updated_on.isoformat()
        data["age_days"] = self.age_days
        return data


# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------
# A dict keyed by id stands in for the HR / ITSM systems. Keeping it module
# level and immutable-by-convention means every test sees identical data.
_EMPLOYEES: dict[str, EmployeeRecord] = {
    "E1001": EmployeeRecord(
        employee_id="E1001",
        full_name="Priya Raman",
        department="Engineering",
        role="Senior Backend Engineer",
        manager_id="E1900",
        employment_type="full_time",
        start_date=date(2021, 3, 15),
        location="Bengaluru",
        pto_days_accrued=25.0,
        pto_days_taken=18.5,
    ),
    "E1002": EmployeeRecord(
        employee_id="E1002",
        full_name="Marcus Webb",
        department="Finance",
        role="Financial Analyst",
        manager_id="E1901",
        employment_type="full_time",
        start_date=date(2026, 9, 1),
        location="London",
        pto_days_accrued=6.24,
        pto_days_taken=2.0,
    ),
    "E1003": EmployeeRecord(
        employee_id="E1003",
        full_name="Dana Oyelaran",
        department="Design",
        role="Product Designer",
        manager_id="E1900",
        employment_type="part_time",
        start_date=date(2024, 11, 4),
        location="Lisbon",
        pto_days_accrued=15.0,
        pto_days_taken=15.0,
    ),
    "E1004": EmployeeRecord(
        employee_id="E1004",
        full_name="Sam Okonkwo",
        department="Engineering",
        role="Contract SRE",
        manager_id="E1900",
        employment_type="contractor",
        start_date=date(2026, 10, 20),
        location="Remote (US)",
        pto_days_accrued=0.0,
        pto_days_taken=0.0,
    ),
    "E1900": EmployeeRecord(
        employee_id="E1900",
        full_name="Lena Fischer",
        department="Engineering",
        role="Engineering Manager",
        manager_id=None,
        employment_type="full_time",
        start_date=date(2019, 1, 7),
        location="Berlin",
        pto_days_accrued=25.0,
        pto_days_taken=20.0,
    ),
}

_TICKETS: dict[str, TicketRecord] = {
    "TKT-4471": TicketRecord(
        ticket_id="TKT-4471",
        requester_id="E1001",
        subject="VPN disconnects every few minutes",
        category="it_access",
        status="in_progress",
        priority="high",
        opened_on=date(2026, 12, 15),
        last_updated_on=date(2026, 12, 19),
        assigned_queue="helpdesk-it-tier2",
        notes=["Collected client log bundle", "Escalated to Network Engineering"],
    ),
    "TKT-4502": TicketRecord(
        ticket_id="TKT-4502",
        requester_id="E1002",
        subject="Expense claim from October not reimbursed",
        category="hr_payroll",
        status="waiting_on_requester",
        priority="normal",
        opened_on=date(2026, 12, 8),
        last_updated_on=date(2026, 12, 11),
        assigned_queue="hr-payroll",
        notes=["Requested itemised receipt for the hotel line"],
    ),
    "TKT-4388": TicketRecord(
        ticket_id="TKT-4388",
        requester_id="E1003",
        subject="Second monitor request",
        category="it_hardware",
        status="resolved",
        priority="low",
        opened_on=date(2026, 11, 20),
        last_updated_on=date(2026, 11, 28),
        assigned_queue="helpdesk-it-tier2",
        resolution="Approved by manager; monitor shipped 2026-11-28.",
    ),
    "TKT-4610": TicketRecord(
        ticket_id="TKT-4610",
        requester_id="E1004",
        subject="Laptop will not boot after update",
        category="it_hardware",
        status="open",
        priority="urgent",
        opened_on=date(2026, 12, 20),
        last_updated_on=date(2026, 12, 20),
        assigned_queue="helpdesk-it-tier2",
    ),
}


# ---------------------------------------------------------------------------
# Fault injection (for exercising the retry wrapper)
# ---------------------------------------------------------------------------
#: Identifiers beginning with this prefix fail transiently before succeeding.
#: This is how the retry logic in ``mcp_server.py`` gets tested end to end
#: without mocking -- the failure is real, just deterministic.
FLAKY_PREFIX: str = "FLAKY-"

#: How many times a given flaky id has been attempted so far.
_flaky_attempts: dict[str, int] = {}

#: Number of transient failures before a flaky id resolves to a real record.
FLAKY_FAILURES_BEFORE_SUCCESS: int = 2


def reset_flaky_state() -> None:
    """Clear fault-injection counters. Call from test fixtures."""
    _flaky_attempts.clear()


def _maybe_fail_transiently(identifier: str) -> str:
    """Apply fault injection, returning the identifier to actually look up.

    A ``FLAKY-TKT-4471`` style id fails twice, then behaves exactly like
    ``TKT-4471``. Returns the de-prefixed identifier once it stops failing.
    """
    if not identifier.startswith(FLAKY_PREFIX):
        return identifier

    seen = _flaky_attempts.get(identifier, 0)
    _flaky_attempts[identifier] = seen + 1
    if seen < FLAKY_FAILURES_BEFORE_SUCCESS:
        raise TransientToolError(
            f"upstream timeout reading {identifier!r} "
            f"(attempt {seen + 1}/{FLAKY_FAILURES_BEFORE_SUCCESS + 1})"
        )
    return identifier[len(FLAKY_PREFIX):]


# ---------------------------------------------------------------------------
# The public lookups
# ---------------------------------------------------------------------------
def lookup_ticket_status(ticket_id: str) -> TicketRecord:
    """Fetch one helpdesk ticket by id.

    Args:
        ticket_id: An identifier shaped like ``TKT-4471``. May carry the
            ``FLAKY-`` prefix to exercise retry behaviour.

    Returns:
        The matching :class:`TicketRecord`.

    Raises:
        InvalidIdentifierError: ``ticket_id`` is empty or not a ``TKT-`` id.
        RecordNotFoundError: No ticket with that id exists.
        TransientToolError: Injected transient failure (retryable).
    """
    resolved = _maybe_fail_transiently(ticket_id.strip())

    if not resolved.upper().startswith("TKT-"):
        raise InvalidIdentifierError(
            f"ticket id must look like 'TKT-1234', got {ticket_id!r}"
        )

    record = _TICKETS.get(resolved.upper())
    if record is None:
        raise RecordNotFoundError(f"no ticket found with id {resolved!r}")
    return record


def lookup_employee_record(employee_id: str) -> EmployeeRecord:
    """Fetch one employee record by id.

    Args:
        employee_id: An identifier shaped like ``E1001``. May carry the
            ``FLAKY-`` prefix to exercise retry behaviour.

    Returns:
        The matching :class:`EmployeeRecord`.

    Raises:
        InvalidIdentifierError: ``employee_id`` is empty or malformed.
        RecordNotFoundError: No employee with that id exists.
        TransientToolError: Injected transient failure (retryable).
    """
    resolved = _maybe_fail_transiently(employee_id.strip())

    normalised = resolved.upper()
    if not (normalised.startswith("E") and normalised[1:].isdigit()):
        raise InvalidIdentifierError(
            f"employee id must look like 'E1001', got {employee_id!r}"
        )

    record = _EMPLOYEES.get(normalised)
    if record is None:
        raise RecordNotFoundError(f"no employee found with id {resolved!r}")
    return record


# Convenience for tests and the eval harness; not exposed over MCP.
def known_employee_ids() -> list[str]:
    return sorted(_EMPLOYEES)


def known_ticket_ids() -> list[str]:
    return sorted(_TICKETS)
