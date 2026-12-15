import pytest
from langchain_core.tools import tool

from app.tools.builtins import register_builtins
from app.tools.catalog import catalog
from app.tools.registry import register_tool, reset_registry_for_tests
from tests.conftest import AlwaysAnswerModel, FakeToolModel, sse_events

CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _no_mcp_refresh(monkeypatch):
    async def noop():
        return None

    monkeypatch.setattr(catalog, "refresh", noop)


@pytest.fixture(autouse=True)
def _no_real_audit(monkeypatch):
    """单测不连真库；要断言审计的用例在自己的测试里再 monkeypatch 成 recorder。"""
    from app.tools import audit

    async def noop(**kwargs):
        return None

    monkeypatch.setattr(audit, "record_tool_audit", noop)


@pytest.fixture(autouse=True)
def fake_write_tool():
    @tool
    def fake_create_ticket(description: str) -> str:
        """创建工单。"""
        CALLS.append(description)
        return "工单已创建：编号 T20261210001"

    reset_registry_for_tests()
    register_builtins()
    register_tool(fake_create_ticket, permission="write")
    catalog.reset_for_tests()
    CALLS.clear()
    yield
    reset_registry_for_tests()
    register_builtins()
    catalog.reset_for_tests()


def _tool_call():
    return (("fake_create_ticket", '{"description": "屏幕坏了"}', "c1"),)


@pytest.mark.asyncio
async def test_resume_confirm_emits_preview_and_final_reply(_wired_client):
    model = FakeToolModel(
        tool_calls=_tool_call(),
        answer=("工单已创建，编号 T20261210001",),
    )
    async with _wired_client(model) as client:
        resp = await client.post(
            "/api/chat",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "message": "帮我建个工单，屏幕坏了",
            },
        )
        events = sse_events(resp.text)
        names = [name for name, _ in events]
        assert "ticket_preview" in names
        assert any(
            name == "done" and data.get("interrupted")
            for name, data in events
        )
        conversation_id = [
            d for n, d in events if n == "done"
        ][0]["conversation_id"]

        resume = await client.post(
            "/api/chat/resume",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "conversation_id": conversation_id,
                "decision": "confirm",
            },
        )
        assert resume.status_code == 200
        text = "".join(
            d["text"] for n, d in sse_events(resume.text) if n == "token"
        )
        assert "T20261210001" in text
        assert CALLS == ["屏幕坏了"]


@pytest.mark.asyncio
async def test_resume_cancel_does_not_execute_tool(
    _wired_client, monkeypatch
):
    recorded = []
    from app.tools import audit as audit_mod

    async def fake_record(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(audit_mod, "record_tool_audit", fake_record)

    model = FakeToolModel(
        tool_calls=_tool_call(),
        answer=("好的，已取消。",),
    )
    async with _wired_client(model) as client:
        resp = await client.post(
            "/api/chat",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "message": "帮我建个工单，屏幕坏了",
            },
        )
        conversation_id = [
            d for n, d in sse_events(resp.text) if n == "done"
        ][0]["conversation_id"]
        resume = await client.post(
            "/api/chat/resume",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "conversation_id": conversation_id,
                "decision": "cancel",
            },
        )
        assert resume.status_code == 200
        text = "".join(
            d["text"] for n, d in sse_events(resume.text) if n == "token"
        )
        assert "好的，已取消。" in text
        assert CALLS == []
        assert any(row["status"] == "权限拒绝" for row in recorded)


@pytest.mark.asyncio
async def test_resume_without_pending_returns_400(_wired_client):
    model = AlwaysAnswerModel("你好")
    async with _wired_client(model) as client:
        resp = await client.post(
            "/api/chat",
            json={"session_id": "s1", "user_id": "u1", "message": "你好"},
        )
        conversation_id = [
            d for n, d in sse_events(resp.text) if n == "done"
        ][0]["conversation_id"]
        resume = await client.post(
            "/api/chat/resume",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "conversation_id": conversation_id,
                "decision": "confirm",
            },
        )
        assert resume.status_code == 400


@pytest.mark.asyncio
async def test_resume_rejects_unknown_decision(_wired_client):
    model = AlwaysAnswerModel("你好")
    async with _wired_client(model) as client:
        resume = await client.post(
            "/api/chat/resume",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "conversation_id": 1,
                "decision": "maybe",
            },
        )
        assert resume.status_code == 400


@pytest.mark.asyncio
async def test_resume_wrong_user_returns_404(_wired_client):
    model = AlwaysAnswerModel("你好")
    async with _wired_client(model) as client:
        resp = await client.post(
            "/api/chat",
            json={"session_id": "s1", "user_id": "u1", "message": "你好"},
        )
        conversation_id = [
            d for n, d in sse_events(resp.text) if n == "done"
        ][0]["conversation_id"]
        resume = await client.post(
            "/api/chat/resume",
            json={
                "session_id": "s1",
                "user_id": "u2",
                "conversation_id": conversation_id,
                "decision": "confirm",
            },
        )
        assert resume.status_code == 404


@pytest.mark.asyncio
async def test_new_message_while_pending_audits_permission_denied(
    _wired_client, monkeypatch
):
    recorded = []
    from app.tools import audit as audit_mod

    async def fake_record(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(audit_mod, "record_tool_audit", fake_record)

    model = FakeToolModel(tool_calls=_tool_call(), answer=("好的。",))
    async with _wired_client(model) as client:
        resp = await client.post(
            "/api/chat",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "message": "帮我建个工单，屏幕坏了",
            },
        )
        conversation_id = [
            d for n, d in sse_events(resp.text) if n == "done"
        ][0]["conversation_id"]

        second = await client.post(
            "/api/chat",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "conversation_id": conversation_id,
                "message": "先不建了，帮我查订单 1001",
            },
        )
        assert second.status_code == 200
        assert any(
            row["status"] == "权限拒绝"
            and row["tool_name"] == "fake_create_ticket"
            for row in recorded
        )
