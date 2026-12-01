"""`POST /api/actions/ticket`：用户点「建工单」才落 tickets。"""

import re

import pytest
from langchain_core.messages import HumanMessage
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from app.agent.runtime import get_agent_graph
from app.main import app
from app.models import Conversation, Message, Ticket
from app.tools.order import list_orders_for_user
from app.tools.runner import ToolOutcome

# 退款端点要求订单属于当前用户；测试统一用该用户订单列表里的第一张。
VALID_ORDER = list_orders_for_user("u1")[0]["order_id"]


def _body(**overrides):
    body = {
        "session_id": "action-s1",
        "user_id": "u1",
        "description": "用户投诉：收到商品破损",
        "ticket_type": "投诉",
    }
    body.update(overrides)
    return body


@pytest.fixture(autouse=True)
def _sqlite_ticket_factory(monkeypatch, sqlite_session_factory):
    """`create_ticket` 工具内部用模块级 async_session_factory，换成 SQLite。"""
    monkeypatch.setattr(
        "app.tools.ticket.async_session_factory", sqlite_session_factory
    )


async def _tickets(factory) -> list[Ticket]:
    async with factory() as session:
        return list(await session.scalars(select(Ticket).order_by(Ticket.ticket_no)))


async def _conversations(factory) -> list[Conversation]:
    async with factory() as session:
        return list(
            await session.scalars(select(Conversation).order_by(Conversation.id))
        )


async def _message_count(factory) -> int:
    async with factory() as session:
        return await session.scalar(select(func.count()).select_from(Message))


@pytest.mark.asyncio
async def test_ticket_action_writes_tickets_row(client, sqlite_session_factory):
    resp = await client.post("/api/actions/ticket", json=_body())

    assert resp.status_code == 200
    assert "工单已创建" in resp.json()["message"]
    tickets = await _tickets(sqlite_session_factory)
    assert len(tickets) == 1
    assert tickets[0].ticket_type == "投诉"
    assert tickets[0].description == "用户投诉：收到商品破损"


@pytest.mark.asyncio
async def test_ticket_action_sets_conversation_status_transferred(
    client, sqlite_session_factory
):
    await client.post("/api/actions/ticket", json=_body())

    conversations = await _conversations(sqlite_session_factory)
    assert len(conversations) == 1
    assert conversations[0].status == "已转人工"


@pytest.mark.asyncio
async def test_invalid_ticket_type_returns_400(client):
    resp = await client.post(
        "/api/actions/ticket", json=_body(ticket_type="物流")
    )

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_tool_failure_returns_502(client, monkeypatch):
    async def broken(*args, **kwargs):
        return ToolOutcome(
            tool_call_id="c1",
            name="create_ticket",
            ok=False,
            content="工单系统暂时不可用",
            elapsed_ms=1,
        )

    monkeypatch.setattr("app.routers.actions.run_tool", broken)

    resp = await client.post("/api/actions/ticket", json=_body())

    assert resp.status_code == 502
    assert "工单系统暂时不可用" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_missing_session_creates_conversation_and_mapping(
    client, store, sqlite_session_factory
):
    resp = await client.post("/api/actions/ticket", json=_body())

    assert resp.status_code == 200
    assert store.get("action-s1") is not None
    assert len(await _conversations(sqlite_session_factory)) == 1


@pytest.mark.asyncio
async def test_no_messages_row_is_written(client, sqlite_session_factory):
    resp = await client.post("/api/actions/ticket", json=_body())

    assert resp.status_code == 200
    # 用户点击动作不是一轮对话；写 messages 会让下一轮模型把它当成自己说过的话
    assert await _message_count(sqlite_session_factory) == 0


def _refund_body(**overrides):
    body = {
        "session_id": "refund-s1",
        "user_id": "u1",
        "order_id": VALID_ORDER,
        "reason": "质量问题",
    }
    body.update(overrides)
    return body


@pytest.mark.asyncio
async def test_refund_action_writes_ticket(client, sqlite_session_factory):
    resp = await client.post("/api/actions/refund", json=_refund_body())

    assert resp.status_code == 200
    assert "退款申请已提交" in resp.json()["message"]
    tickets = await _tickets(sqlite_session_factory)
    assert len(tickets) == 1
    assert tickets[0].ticket_type == "售后"
    assert VALID_ORDER in tickets[0].description
    assert "质量问题" in tickets[0].description


@pytest.mark.asyncio
async def test_refund_action_is_idempotent(client, sqlite_session_factory):
    first = await client.post("/api/actions/refund", json=_refund_body())
    second = await client.post("/api/actions/refund", json=_refund_body())

    assert first.status_code == 200 and second.status_code == 200
    assert len(await _tickets(sqlite_session_factory)) == 1
    first_no = re.search(r"T\d{11}", first.json()["message"]).group(0)
    second_no = re.search(r"T\d{11}", second.json()["message"]).group(0)
    assert first_no == second_no


@pytest.mark.asyncio
async def test_refund_rejects_foreign_order(client):
    resp = await client.post(
        "/api/actions/refund", json=_refund_body(order_id="NOT-AN-ORDER")
    )

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_refund_accepts_checkpoint_order(client, sqlite_session_factory):
    class _Snapshot:
        values = {"refund_order": {"order_id": "1001"}}

    class _FakeGraph:
        async def aget_state(self, config):
            return _Snapshot()

    # client fixture 的 teardown 会 clear() 全部 dependency_overrides；这个
    # 临时覆盖不会泄漏到别的用例。
    app.dependency_overrides[get_agent_graph] = lambda: _FakeGraph()

    resp = await client.post(
        "/api/actions/refund", json=_refund_body(order_id="1001")
    )

    assert resp.status_code == 200
    assert len(await _tickets(sqlite_session_factory)) == 1


@pytest.mark.asyncio
async def test_refund_accepts_order_from_conversation_history(
    client, sqlite_session_factory
):
    class _Snapshot:
        values = {
            "messages": [HumanMessage("订单 1001 能退吗")],
            "refund_order": None,
        }

    class _FakeGraph:
        async def aget_state(self, config):
            return _Snapshot()

    app.dependency_overrides[get_agent_graph] = lambda: _FakeGraph()

    resp = await client.post(
        "/api/actions/refund", json=_refund_body(order_id="1001")
    )

    assert resp.status_code == 200
    assert len(await _tickets(sqlite_session_factory)) == 1


@pytest.mark.asyncio
async def test_refund_checkpoint_failure_returns_503(client):
    class _BrokenGraph:
        async def aget_state(self, config):
            raise RuntimeError("checkpoint down")

    app.dependency_overrides[get_agent_graph] = lambda: _BrokenGraph()

    resp = await client.post(
        "/api/actions/refund", json=_refund_body(order_id="1001")
    )

    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_refund_db_failure_returns_503(client, monkeypatch):
    async def broken(*args, **kwargs):
        raise SQLAlchemyError("db down")

    monkeypatch.setattr("app.routers.actions.find_refund_ticket", broken)

    resp = await client.post("/api/actions/refund", json=_refund_body())

    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_refund_invalid_reason_returns_400(client):
    resp = await client.post(
        "/api/actions/refund", json=_refund_body(reason="随便")
    )

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_refund_tool_failure_returns_502(client, monkeypatch):
    async def broken(*args, **kwargs):
        return ToolOutcome(
            tool_call_id="c1",
            name="create_ticket",
            ok=False,
            content="工单系统暂时不可用",
            elapsed_ms=1,
        )

    monkeypatch.setattr("app.routers.actions.run_tool", broken)

    resp = await client.post("/api/actions/refund", json=_refund_body())

    assert resp.status_code == 502
    assert "工单系统暂时不可用" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_refund_no_messages_row(client, sqlite_session_factory):
    resp = await client.post("/api/actions/refund", json=_refund_body())

    assert resp.status_code == 200
    assert await _message_count(sqlite_session_factory) == 0


@pytest.mark.asyncio
async def test_refund_missing_session_creates_conversation(
    client, store, sqlite_session_factory
):
    resp = await client.post("/api/actions/refund", json=_refund_body())

    assert resp.status_code == 200
    assert store.get("refund-s1") is not None
    assert len(await _conversations(sqlite_session_factory)) == 1
