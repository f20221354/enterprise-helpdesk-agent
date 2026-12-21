"""Tests for the data layer (``tools.py``) and its MCP guards (``mcp_server.py``).

Two layers, tested separately:

* ``tools.py`` must raise the *right kind* of exception, because the retry
  wrapper's correctness depends entirely on that distinction.
* ``mcp_server.py`` must convert every one of those outcomes into a
  ``ToolResult`` value, enforce auth, and retry exactly the retryable ones.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from typing import Callable

import pytest

from src import config, tools
from src.mcp_server import (
    AuthenticationError,
    ToolResult,
    call_lookup_employee_record,
    call_lookup_ticket_status,
    mcp_server,
    require_auth,
    with_retry,
)


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------
class TestLookupEmployeeRecord:
    def test_returns_typed_record(self) -> None:
        record = tools.lookup_employee_record("E1001")
        assert isinstance(record, tools.EmployeeRecord)
        assert record.full_name == "Priya Raman"
        assert record.employment_type == "full_time"

    def test_id_is_case_insensitive(self) -> None:
        assert tools.lookup_employee_record("e1001").employee_id == "E1001"

    def test_pto_remaining_is_derived_not_stored(self) -> None:
        record = tools.lookup_employee_record("E1001")
        assert record.pto_days_remaining == pytest.approx(
            record.pto_days_accrued - record.pto_days_taken
        )

    def test_tenure_months_uses_frozen_reference_date(self) -> None:
        """Tenure must not drift as real time passes, or the eval rots."""
        record = tools.lookup_employee_record("E1002")  # started 2026-09-01
        # REFERENCE_DATE is 2026-12-21 -> 3 complete months.
        assert record.tenure_months == 3

    def test_tenure_is_never_negative_for_future_start(self) -> None:
        future = tools.EmployeeRecord(
            employee_id="E9000",
            full_name="Future Hire",
            department="Eng",
            role="Engineer",
            manager_id=None,
            employment_type="full_time",
            start_date=date(2027, 6, 1),
            location="Remote",
            pto_days_accrued=0.0,
            pto_days_taken=0.0,
        )
        assert future.tenure_months == 0

    def test_missing_record_raises_not_found(self) -> None:
        with pytest.raises(tools.RecordNotFoundError):
            tools.lookup_employee_record("E9999")

    def test_malformed_id_raises_invalid_identifier(self) -> None:
        with pytest.raises(tools.InvalidIdentifierError):
            tools.lookup_employee_record("not-an-id")

    def test_json_dict_is_serialisable_and_includes_derived_fields(self) -> None:
        payload = tools.lookup_employee_record("E1001").to_json_dict()
        json.dumps(payload)  # must not raise: dates have to be strings
        assert payload["start_date"] == "2021-03-15"
        assert "pto_days_remaining" in payload
        assert "tenure_months" in payload


class TestLookupTicketStatus:
    def test_returns_typed_record(self) -> None:
        record = tools.lookup_ticket_status("TKT-4471")
        assert isinstance(record, tools.TicketRecord)
        assert record.status == "in_progress"

    def test_age_days_uses_frozen_reference_date(self) -> None:
        # Opened 2026-12-15, reference date 2026-12-21.
        assert tools.lookup_ticket_status("TKT-4471").age_days == 6

    def test_missing_ticket_raises_not_found(self) -> None:
        with pytest.raises(tools.RecordNotFoundError):
            tools.lookup_ticket_status("TKT-9999")

    def test_malformed_id_raises_invalid_identifier(self) -> None:
        with pytest.raises(tools.InvalidIdentifierError):
            tools.lookup_ticket_status("4471")


class TestFaultInjection:
    def test_flaky_id_fails_then_succeeds(self) -> None:
        """The injected failure is real and deterministic, not mocked."""
        for _ in range(tools.FLAKY_FAILURES_BEFORE_SUCCESS):
            with pytest.raises(tools.TransientToolError):
                tools.lookup_ticket_status("FLAKY-TKT-4471")

        record = tools.lookup_ticket_status("FLAKY-TKT-4471")
        assert record.ticket_id == "TKT-4471"

    def test_reset_clears_counters(self) -> None:
        with pytest.raises(tools.TransientToolError):
            tools.lookup_ticket_status("FLAKY-TKT-4471")
        tools.reset_flaky_state()
        with pytest.raises(tools.TransientToolError):
            tools.lookup_ticket_status("FLAKY-TKT-4471")


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
class TestRequireAuth:
    def test_valid_token_passes(self, auth_token: str) -> None:
        require_auth(auth_token)  # must not raise

    @pytest.mark.parametrize("bad", [None, "", "wrong-token"])
    def test_fails_closed(self, bad: str | None) -> None:
        with pytest.raises(AuthenticationError):
            require_auth(bad)


# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------
class TestWithRetry:
    def test_succeeds_first_time_without_sleeping(
        self, no_sleep: Callable[[float], None]
    ) -> None:
        result, attempts = with_retry(lambda: "ok", sleep=no_sleep)
        assert (result, attempts) == ("ok", 1)
        assert no_sleep.calls == []  # type: ignore[attr-defined]

    def test_retries_until_success(self, no_sleep: Callable[[float], None]) -> None:
        calls = {"n": 0}

        def flaky() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise tools.TransientToolError("boom")
            return "ok"

        result, attempts = with_retry(flaky, sleep=no_sleep)
        assert result == "ok"
        assert attempts == 3

    def test_backoff_is_exponential(self, no_sleep: Callable[[float], None]) -> None:
        def always_fails() -> None:
            raise tools.TransientToolError("boom")

        with pytest.raises(tools.TransientToolError):
            with_retry(always_fails, attempts=4, base_delay=0.1, sleep=no_sleep)

        # Three sleeps for four attempts, doubling each time.
        assert no_sleep.calls == pytest.approx([0.1, 0.2, 0.4])  # type: ignore[attr-defined]

    def test_raises_after_budget_exhausted(
        self, no_sleep: Callable[[float], None]
    ) -> None:
        def always_fails() -> None:
            raise tools.TransientToolError("boom")

        with pytest.raises(tools.TransientToolError):
            with_retry(always_fails, attempts=2, sleep=no_sleep)

    def test_does_not_retry_permanent_errors(
        self, no_sleep: Callable[[float], None]
    ) -> None:
        """A not-found is final. Retrying it would just add latency."""
        calls = {"n": 0}

        def not_found() -> None:
            calls["n"] += 1
            raise tools.RecordNotFoundError("nope")

        with pytest.raises(tools.RecordNotFoundError):
            with_retry(not_found, sleep=no_sleep)

        assert calls["n"] == 1


# ---------------------------------------------------------------------------
# Guarded calls -- the path the agent actually uses
# ---------------------------------------------------------------------------
class TestGuardedCalls:
    def test_success_returns_ok_envelope(self, auth_token: str) -> None:
        result = call_lookup_employee_record("E1001", token=auth_token)
        assert isinstance(result, ToolResult)
        assert result.ok is True
        assert result.data is not None
        assert result.data["full_name"] == "Priya Raman"
        assert result.attempts == 1

    @pytest.mark.parametrize("bad", [None, "wrong-token"])
    def test_auth_failure_is_reported_not_raised(self, bad: str | None) -> None:
        result = call_lookup_ticket_status("TKT-4471", token=bad)
        assert result.ok is False
        assert result.error_type == "auth"
        assert result.data is None

    def test_auth_failure_does_not_reach_the_backend(self) -> None:
        """Fail closed: a bad token must not even attempt a lookup."""
        result = call_lookup_ticket_status("TKT-4471", token="wrong-token")
        assert result.attempts == 0

    def test_not_found_is_reported_with_its_own_type(self, auth_token: str) -> None:
        result = call_lookup_ticket_status("TKT-9999", token=auth_token)
        assert (result.ok, result.error_type) == (False, "not_found")

    def test_invalid_input_is_distinct_from_not_found(self, auth_token: str) -> None:
        result = call_lookup_employee_record("garbage", token=auth_token)
        assert (result.ok, result.error_type) == (False, "invalid_input")

    def test_retry_recovers_transient_failure(
        self, auth_token: str, no_sleep: Callable[[float], None]
    ) -> None:
        result = call_lookup_ticket_status(
            "FLAKY-TKT-4471", token=auth_token, sleep=no_sleep
        )
        assert result.ok is True
        assert result.attempts == tools.FLAKY_FAILURES_BEFORE_SUCCESS + 1

    def test_exhausted_retries_report_transient(
        self,
        auth_token: str,
        no_sleep: Callable[[float], None],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(tools, "FLAKY_FAILURES_BEFORE_SUCCESS", 99)
        result = call_lookup_ticket_status(
            "FLAKY-TKT-4471", token=auth_token, sleep=no_sleep
        )
        assert result.ok is False
        assert result.error_type == "transient"
        assert result.attempts == config.TOOL_MAX_ATTEMPTS

    def test_guarded_calls_never_raise(self, auth_token: str) -> None:
        """The whole point of the envelope: the graph can't be crashed by a tool."""
        for bad_input in ["", "???", "TKT-0000", "E0000"]:
            assert call_lookup_ticket_status(bad_input, token=auth_token).ok is False
            assert call_lookup_employee_record(bad_input, token=auth_token).ok is False


# ---------------------------------------------------------------------------
# The MCP surface
# ---------------------------------------------------------------------------
class TestMCPServer:
    def test_exposes_both_tools_with_schemas(self) -> None:
        listed = asyncio.run(mcp_server.list_tools())
        by_name = {tool.name: tool for tool in listed}

        assert {"lookup_ticket_status", "lookup_employee_record"} <= set(by_name)

        ticket_params = by_name["lookup_ticket_status"].input_schema["properties"]
        assert {"ticket_id", "auth_token"} <= set(ticket_params)

    def test_tools_have_descriptions(self) -> None:
        """An MCP tool without a description is unusable by a model."""
        for tool in asyncio.run(mcp_server.list_tools()):
            assert tool.description and len(tool.description) > 20

    def test_call_tool_returns_structured_success(self, auth_token: str) -> None:
        result = asyncio.run(
            mcp_server.call_tool(
                "lookup_ticket_status",
                {"ticket_id": "TKT-4388", "auth_token": auth_token},
            )
        )
        payload = result.structured_content
        assert payload is not None
        assert payload["ok"] is True
        assert payload["data"]["status"] == "resolved"

    def test_call_tool_surfaces_auth_failure_as_data(self) -> None:
        """A rejected call still returns a readable envelope, not a transport error."""
        result = asyncio.run(
            mcp_server.call_tool(
                "lookup_employee_record",
                {"employee_id": "E1001", "auth_token": "wrong"},
            )
        )
        payload = result.structured_content
        assert payload is not None
        assert payload["ok"] is False
        assert payload["error_type"] == "auth"
