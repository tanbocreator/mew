"""消息仓储：追加、读最近 N 条。

tool_calls 存原样 OpenAI 线格式（function.arguments 是 JSON 字符串），
落库断言用**换一个 session** 读回来验证：同一 session 读会命中身份映射，
拿回的是内存里的原对象，根本测不到 JSON 序列化往返（spec §7.4）。
"""

import pytest

from app.repositories.conversations import create_conversation
from app.repositories.messages import (
    MessageRow,
    append_many,
    first_user_content,
    list_after,
    list_for_conversation,
    list_recent_after,
    recent,
)


@pytest.mark.asyncio
async def test_recent_returns_chronological_order_and_respects_limit(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    await append_many(sqlite_session, [
        MessageRow(cid, "user", f"第{i}条", None, None) for i in range(5)
    ])
    rows = await recent(sqlite_session, cid, limit=3)
    assert [r.content for r in rows] == ["第2条", "第3条", "第4条"]


@pytest.mark.asyncio
async def test_recent_unknown_conversation_returns_empty(sqlite_session):
    rows = await recent(sqlite_session, conversation_id=9999, limit=3)
    assert rows == []


@pytest.mark.asyncio
async def test_append_many_persists_tool_calls_json(
    sqlite_session, sqlite_session_factory
):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    tool_calls = [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "query_order", "arguments": '{"order_id": "1001"}'},
    }]
    await append_many(sqlite_session, [
        MessageRow(cid, "assistant", None, tool_calls, None)
    ])
    async with sqlite_session_factory() as fresh:
        rows = await recent(fresh, cid, limit=10)
    assert rows[0].tool_calls == tool_calls


@pytest.mark.asyncio
async def test_append_many_returns_ids_and_list_after_respects_bounds(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")

    ids = await append_many(sqlite_session, [
        MessageRow(cid, "user", f"第{i}条", None, None) for i in range(5)
    ])

    assert len(ids) == 5 and ids == sorted(ids)
    rows = await list_after(
        sqlite_session, cid, after_id=ids[1], before_id=ids[4]
    )
    assert [r.content for r in rows] == ["第2条", "第3条"]
    assert [r.id for r in rows] == ids[2:4]


@pytest.mark.asyncio
async def test_list_for_conversation_returns_chronological_and_limited(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    await append_many(sqlite_session, [
        MessageRow(cid, "user", f"第{i}条", None, None) for i in range(5)
    ])

    rows = await list_for_conversation(sqlite_session, cid, limit=3)

    assert [r.content for r in rows] == ["第2条", "第3条", "第4条"]
    assert all(r.id is not None for r in rows)


@pytest.mark.asyncio
async def test_list_after_unknown_conversation_returns_empty(sqlite_session):
    assert await list_after(sqlite_session, 9999, after_id=None) == []


@pytest.mark.asyncio
async def test_list_recent_after_returns_tail_in_chronological_order(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    ids = await append_many(sqlite_session, [
        MessageRow(cid, "user", f"第{i}条", None, None) for i in range(5)
    ])

    rows = await list_recent_after(
        sqlite_session, cid, after_id=ids[0], limit=2
    )

    assert [row.content for row in rows] == ["第3条", "第4条"]
    assert [row.id for row in rows] == ids[3:5]


@pytest.mark.asyncio
async def test_list_recent_after_respects_before_id(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    ids = await append_many(sqlite_session, [
        MessageRow(cid, "user", f"第{i}条", None, None) for i in range(5)
    ])

    rows = await list_recent_after(
        sqlite_session, cid, after_id=None, before_id=ids[4], limit=2
    )

    assert [row.content for row in rows] == ["第2条", "第3条"]


@pytest.mark.asyncio
async def test_first_user_content_skips_assistant(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    await append_many(sqlite_session, [
        MessageRow(cid, "assistant", "欢迎", None, None),
        MessageRow(cid, "user", "第一个问题", None, None),
        MessageRow(cid, "user", "第二个问题", None, None),
    ])

    assert await first_user_content(sqlite_session, cid) == "第一个问题"
