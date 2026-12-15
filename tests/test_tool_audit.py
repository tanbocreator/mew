import asyncio

import pytest
from langchain_core.tools import tool
from sqlalchemy import select

from app.agent.tool_exec import execute_tool
from app.models import ToolAuditLog
from app.repositories.audit import insert_audit
from app.tools import audit
from app.tools.engine import execute
from app.tools.runner import TurnArtifacts
from app.tools.spec import spec_from_tool


@tool
def ok_tool(text: str) -> str:
    """正常返回。"""
    return text


@tool
def fail_tool(text: str) -> str:
    """总是抛错。"""
    raise ValueError("boom")


@tool
async def slow_tool(seconds: float) -> str:
    """慢工具。"""
    await asyncio.sleep(seconds)
    return "done"


def _call(name: str, args: dict, call_id: str = "c1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.mark.asyncio
async def test_insert_audit_roundtrip(sqlite_session):
    await insert_audit(
        sqlite_session,
        conversation_id=1,
        tool_call_id="c1",
        tool_name="query_order",
        source="builtin",
        arguments={"order_id": "1001"},
        result_summary="订单 1001",
        status=audit.STATUS_SUCCESS,
        error=None,
        retries=1,
        elapsed_ms=12,
    )
    row = (await sqlite_session.scalars(select(ToolAuditLog))).one()
    assert row.status == "成功" and row.retries == 1
    assert row.arguments == {"order_id": "1001"}


@pytest.mark.real_tool_audit
@pytest.mark.asyncio
async def test_record_audit_swallows_write_failure(monkeypatch):
    class Boom:
        def __call__(self):
            raise RuntimeError("db down")

    monkeypatch.setattr(audit, "async_session_factory", Boom())
    await audit.record_tool_audit(
        conversation_id=1, tool_call_id="c1", tool_name="x",
        source="builtin", arguments=None, result_summary=None,
        status=audit.STATUS_FAILURE, error="e", retries=0, elapsed_ms=0,
    )  # 不抛


def test_summary_text_truncates():
    text = audit.summary_text("中" * 600, 500)
    assert len(text) == 501 and text.endswith("…")


@pytest.mark.asyncio
async def test_engine_records_audit_statuses(monkeypatch):
    recorded: list[dict] = []

    async def fake_record(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(audit, "record_tool_audit", fake_record)

    ok_spec = spec_from_tool(ok_tool, source="builtin")
    await execute(_call("ok_tool", {"text": "x"}), conversation_id=1, spec=ok_spec)
    assert recorded[-1]["status"] == audit.STATUS_SUCCESS

    await execute(_call("ok_tool", {}), conversation_id=1, spec=ok_spec)
    assert recorded[-1]["status"] == audit.STATUS_VALIDATION

    write_spec = spec_from_tool(ok_tool, source="builtin", permission="write")
    await execute(_call("ok_tool", {"text": "x"}), conversation_id=1, spec=write_spec)
    assert recorded[-1]["status"] == audit.STATUS_PERMISSION

    fail_spec = spec_from_tool(fail_tool, source="builtin")
    await execute(_call("fail_tool", {"text": "x"}), conversation_id=1, spec=fail_spec)
    assert recorded[-1]["status"] == audit.STATUS_FAILURE

    slow_spec = spec_from_tool(slow_tool, source="builtin", permission="write")
    await execute(
        _call("slow_tool", {"seconds": 0.2}),
        conversation_id=1,
        timeout_seconds=0.01,
        allow_write=True,
        spec=slow_spec,
    )
    assert recorded[-1]["status"] == audit.STATUS_TIMEOUT
    assert recorded[-1]["retries"] == 0


@pytest.mark.asyncio
async def test_unknown_tool_through_execute_tool_is_audited(monkeypatch):
    """真实 Agent 路径的未知工具也要进 engine，落 source=unknown / 失败。"""
    recorded: list[dict] = []

    async def fake_record(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(audit, "record_tool_audit", fake_record)

    outcome = await execute_tool(
        {"name": "no_such_tool", "args": {}, "id": "c1", "type": "tool_call"},
        1,
        TurnArtifacts(),
    )
    assert outcome.ok is False
    assert "没有名为" in outcome.content
    assert recorded
    assert recorded[-1]["source"] == "unknown"
    assert recorded[-1]["status"] == audit.STATUS_FAILURE
