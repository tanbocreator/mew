"""`POST /api/chat` 的 ch05 集成：SSE、落库、参数/DB/预算错误。

图本身的路由与检查点行为在 `test_agent_graph.py`；这里验的是 HTTP 那层：
依赖阶段的状态码、SSE 序列化、user 落库与写队列收尾。
"""

import logging
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.agent.streaming import TurnInput
from app.config import settings
from app.memory import SessionStore
from app.models import Conversation, Message
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many
from app.repositories.summaries import append_and_advance
from app.routers.chat import _turn_dep
from app.schemas import ChatRequest
from tests.conftest import (
    conversation_count,
    flush,
    message_rows,
    sse_events,
)


def _body(**overrides):
    body = {
        "session_id": "s1",
        "user_id": "u1",
        "message": "订单 1001 的物流到哪了",
    }
    body.update(overrides)
    return body


@pytest.mark.asyncio
async def test_streams_token_then_done(client):
    resp = await client.post("/api/chat", json=_body())

    assert resp.status_code == 200
    events = sse_events(resp.text)
    names = [name for name, _ in events]
    assert "token" in names
    assert names[-1] == "done"
    assert any(
        data["text"] == "测试回答" for name, data in events if name == "token"
    )
    done = [data for name, data in events if name == "done"][0]
    assert done["session_id"] == "s1"


@pytest.mark.asyncio
async def test_persists_user_and_assistant_rows(client, write_queue, sqlite_session_factory):
    resp = await client.post("/api/chat", json=_body(user_id="visitor-42"))

    assert resp.status_code == 200
    await flush(write_queue)
    rows = await message_rows(sqlite_session_factory)
    assert [role for role, _ in rows] == ["user", "assistant"]
    assert rows[0][1] == "订单 1001 的物流到哪了"
    assert rows[1][1] == "测试回答"


@pytest.mark.asyncio
async def test_blank_message_returns_400(client):
    resp = await client.post("/api/chat", json=_body(message="   "))

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_missing_user_id_returns_400(client):
    body = _body()
    body.pop("user_id")

    resp = await client.post("/api/chat", json=body)

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_context_overflow_returns_400(client, monkeypatch):
    monkeypatch.setattr(settings, "model_context_window", 50)

    resp = await client.post("/api/chat", json=_body(message="长" * 1000))

    assert resp.status_code == 400
    assert "上下文预算不足" in resp.text


@pytest.mark.asyncio
async def test_db_failure_returns_503(client, monkeypatch):
    async def broken(*args, **kwargs):
        raise SQLAlchemyError("库挂了")

    monkeypatch.setattr("app.routers.chat.list_recent_after", broken)

    resp = await client.post("/api/chat", json=_body())

    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_two_turns_share_checkpoint_messages(
    client, write_queue, sqlite_session_factory
):
    first = await client.post("/api/chat", json=_body(message="订单 1001 的物流"))
    second = await client.post(
        "/api/chat", json=_body(message="订单 1002 的物流")
    )

    assert first.status_code == 200 and second.status_code == 200
    await flush(write_queue)
    rows = await message_rows(sqlite_session_factory)
    assert [role for role, _ in rows] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


@pytest.mark.asyncio
async def test_chat_accepts_selected_order_id(client):
    resp = await client.post(
        "/api/chat",
        json=_body(
            message="我选择订单 SO1，继续申请退款",
            selected_order_id="SO1",
        ),
    )

    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_blank_selected_order_id_returns_400(client):
    resp = await client.post(
        "/api/chat",
        json=_body(message="继续", selected_order_id="   "),
    )

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_two_sessions_are_independent(
    client, write_queue, sqlite_session_factory
):
    first = await client.post(
        "/api/chat", json=_body(session_id="a", message="订单 1 的物流")
    )
    second = await client.post(
        "/api/chat", json=_body(session_id="b", message="订单 2 的物流")
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    await flush(write_queue)

    assert await conversation_count(sqlite_session_factory) == 2


@pytest.mark.asyncio
async def test_chat_continues_explicit_conversation(
    client, write_queue, sqlite_session_factory
):
    first = await client.post("/api/chat", json=_body(session_id="s1"))
    cid = [
        data for name, data in sse_events(first.text) if name == "done"
    ][0]["conversation_id"]

    second = await client.post(
        "/api/chat", json=_body(session_id="s2", conversation_id=cid)
    )

    assert second.status_code == 200
    assert await conversation_count(sqlite_session_factory) == 1


@pytest.mark.asyncio
async def test_chat_rejects_other_users_conversation(client):
    other = await client.post(
        "/api/chat", json=_body(session_id="other", user_id="other")
    )
    other_id = [
        data for name, data in sse_events(other.text) if name == "done"
    ][0]["conversation_id"]

    resp = await client.post(
        "/api/chat", json=_body(conversation_id=other_id, user_id="u1")
    )

    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_chat_returns_400_when_user_input_over_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "max_user_input_tokens", 1)

    resp = await client.post("/api/chat", json=_body(message="长" * 100))

    assert resp.status_code == 400
    assert "上下文" in resp.text or "输入" in resp.text


@pytest.mark.asyncio
async def test_done_includes_conversation_id(client):
    resp = await client.post("/api/chat", json=_body())

    done = [data for name, data in sse_events(resp.text) if name == "done"][0]

    assert "conversation_id" in done


@pytest.mark.asyncio
async def test_wait_writes_is_called(client, write_queue, monkeypatch):
    calls: list[float] = []

    async def fake_wait(timeout: float) -> bool:
        calls.append(timeout)
        return True

    monkeypatch.setattr(write_queue, "wait_writes", fake_wait)

    resp = await client.post("/api/chat", json=_body())

    assert resp.status_code == 200
    assert calls


@pytest.mark.asyncio
async def test_barrier_failure_returns_503_and_writes_no_user(
    client, write_queue, sqlite_session_factory, monkeypatch
):
    async def fail_wait(timeout):
        return False

    monkeypatch.setattr(write_queue, "wait_writes", fail_wait)

    resp = await client.post("/api/chat", json=_body())

    assert resp.status_code == 503
    await flush(write_queue)
    assert await message_rows(sqlite_session_factory) == []


@pytest.mark.asyncio
async def test_history_ctx_logs_summary_when_checkpoint_empty_but_db_has_one(
    client, sqlite_session_factory, caplog
):
    async with sqlite_session_factory() as session:
        cid = await create_conversation(session, user_id="u1")
        await append_many(session, [
            MessageRow(cid, "user", "订单 1001 能退吗", None, None),
            MessageRow(cid, "assistant", "可以", None, None),
        ])
        await append_and_advance(
            session,
            conversation_id=cid,
            content="用户问过订单 1001 的退款",
            from_msg_id=1,
            upto_msg_id=2,
        )

    with caplog.at_level("INFO", logger="app.context"):
        resp = await client.post(
            "/api/chat",
            json=_body(session_id="seed", conversation_id=cid, message="那物流呢"),
        )

    assert resp.status_code == 200
    assert "history_ctx" in caplog.text
    assert "用户问过订单 1001 的退款" in caplog.text


@pytest.mark.asyncio
async def test_history_ctx_is_logged_for_chitchat_turn(client, caplog):
    with caplog.at_level("INFO", logger="app.context"):
        resp = await client.post("/api/chat", json=_body(message="你好"))

    assert resp.status_code == 200
    assert "history_ctx" in caplog.text


@pytest.mark.asyncio
async def test_turn_dep_sees_summary_committed_during_barrier(
    sqlite_session, sqlite_session_factory
):
    """屏障期间别的 session 提交了摘要，重读必须看见新投影/锚点。"""
    async with sqlite_session_factory() as session:
        cid = await create_conversation(session, user_id="u1")

    class FakeGraph:
        async def aget_state(self, config):
            return SimpleNamespace(values={})

    class CommitDuringBarrier:
        async def wait_writes(self, timeout):
            async with sqlite_session_factory() as other:
                await append_and_advance(
                    other,
                    conversation_id=cid,
                    content="屏障期间摘要",
                    from_msg_id=1,
                    upto_msg_id=2,
                )
            return True

    class FakeSummary:
        def trigger(self, **kwargs):
            return False

    store = SessionStore(max_sessions=10, ttl_seconds=60)
    req = ChatRequest(
        session_id="s",
        user_id="u1",
        message="那物流呢",
        conversation_id=cid,
    )

    turn = await _turn_dep(
        req,
        session=sqlite_session,
        store=store,
        graph=FakeGraph(),
        write_queue=CommitDuringBarrier(),
        summary_manager=FakeSummary(),
    )

    assert "屏障期间摘要" in turn.history_ctx["summary"]
    assert turn.summary_upto_msg_id == 2


@pytest.mark.asyncio
async def test_turn_dep_passes_current_user_msg_id(
    sqlite_session, sqlite_session_factory
):
    store = SessionStore(max_sessions=10, ttl_seconds=60)

    class FakeGraph:
        async def aget_state(self, config):
            return SimpleNamespace(values={})

    class FakeQueue:
        async def wait_writes(self, timeout):
            return True

    class FakeSummary:
        def trigger(self, **kwargs):
            return False

    req = ChatRequest(session_id="s", user_id="u", message="你好")
    turn = await _turn_dep(
        req,
        session=sqlite_session,
        store=store,
        graph=FakeGraph(),
        write_queue=FakeQueue(),
        summary_manager=FakeSummary(),
    )

    async with sqlite_session_factory() as fresh:
        row = await fresh.scalar(
            select(Message)
            .where(Message.conversation_id == turn.conversation_id)
            .order_by(Message.id.desc())
            .limit(1)
        )

    assert isinstance(turn, TurnInput)
    assert turn.current_user_msg_id is not None
    assert row.id == turn.current_user_msg_id
