"""`POST /api/chat` 的 ch05 集成：SSE、落库、参数/DB/预算错误。

图本身的路由与检查点行为在 `test_agent_graph.py`；这里验的是 HTTP 那层：
依赖阶段的状态码、SSE 序列化、user 落库与写队列收尾。
"""

import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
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
    monkeypatch.setattr(settings, "context_token_budget", 50)

    resp = await client.post("/api/chat", json=_body(message="长" * 1000))

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_db_failure_returns_503(client, monkeypatch):
    async def broken(*args, **kwargs):
        raise SQLAlchemyError("库挂了")

    monkeypatch.setattr("app.routers.chat.recent", broken)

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
