"""多会话只读接口：列表（预览/已摘要/排序）与历史回载（ch07 spec §13.2）。"""

import pytest

from app.config import settings
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many
from app.repositories.summaries import append_and_advance
from tests.conftest import flush, sse_events


def _body(**overrides):
    body = {
        "session_id": "s1",
        "user_id": "u1",
        "message": "订单 1001 的物流到哪了",
    }
    body.update(overrides)
    return body


async def _cid(client, session_id: str = "s1", user_id: str = "u1") -> int:
    resp = await client.post(
        "/api/chat", json=_body(session_id=session_id, user_id=user_id)
    )
    return [
        data for name, data in sse_events(resp.text) if name == "done"
    ][0]["conversation_id"]


@pytest.mark.asyncio
async def test_list_conversations_preview_and_order(client, write_queue):
    await client.post(
        "/api/chat", json=_body(session_id="a", message="第一个问题")
    )
    await client.post(
        "/api/chat", json=_body(session_id="b", message="第二个问题")
    )
    await flush(write_queue)

    resp = await client.get("/api/conversations", params={"user_id": "u1"})

    assert resp.status_code == 200
    items = resp.json()["items"]
    assert [item["preview"] for item in items] == ["第二个问题", "第一个问题"]
    assert items[0]["summarized"] is False
    assert items[0]["updated_at"]


@pytest.mark.asyncio
async def test_messages_reject_other_user(client):
    other_id = await _cid(client, session_id="a", user_id="other")

    resp = await client.get(
        f"/api/conversations/{other_id}/messages",
        params={"user_id": "u1"},
    )

    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_messages_returns_chronological_rows(client, write_queue):
    cid = await _cid(client)
    await flush(write_queue)

    resp = await client.get(
        f"/api/conversations/{cid}/messages", params={"user_id": "u1"}
    )

    assert resp.status_code == 200
    items = resp.json()["items"]
    assert [item["role"] for item in items] == ["user", "assistant"]
    assert [item["id"] for item in items] == sorted(
        item["id"] for item in items
    )
    assert items[0]["created_at"]


@pytest.mark.asyncio
async def test_summarized_marker_true(client, sqlite_session_factory):
    cid = await _cid(client)
    async with sqlite_session_factory() as session:
        await append_and_advance(
            session,
            conversation_id=cid,
            content="用户问过订单 1001",
            from_msg_id=1,
            upto_msg_id=2,
        )

    resp = await client.get("/api/conversations", params={"user_id": "u1"})

    assert resp.json()["items"][0]["summarized"] is True


@pytest.mark.asyncio
async def test_missing_user_id_returns_400(client):
    resp = await client.get("/api/conversations")

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_blank_user_id_returns_400(client):
    resp = await client.get(
        "/api/conversations", params={"user_id": "   "}
    )

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_history_respects_limit(
    client, sqlite_session_factory, monkeypatch
):
    monkeypatch.setattr(settings, "conversation_history_limit", 2)
    async with sqlite_session_factory() as session:
        cid = await create_conversation(session, user_id="u1")
        await append_many(session, [
            MessageRow(cid, "user", f"第{i}条", None, None) for i in range(3)
        ])

    resp = await client.get(
        f"/api/conversations/{cid}/messages", params={"user_id": "u1"}
    )

    assert [item["content"] for item in resp.json()["items"]] == [
        "第1条",
        "第2条",
    ]


@pytest.mark.asyncio
async def test_preview_truncated_to_30_chars(client, write_queue):
    await client.post(
        "/api/chat", json=_body(message="长" * 50)
    )
    await flush(write_queue)

    resp = await client.get("/api/conversations", params={"user_id": "u1"})

    preview = resp.json()["items"][0]["preview"]
    assert len(preview) == 31
    assert preview.endswith("…")
