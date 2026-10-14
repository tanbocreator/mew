"""消息仓储：追加、读最近 N 条。

tool_calls 存原样 OpenAI 线格式（function.arguments 是 JSON 字符串），
落库断言用**换一个 session** 读回来验证：同一 session 读会命中身份映射，
拿回的是内存里的原对象，根本测不到 JSON 序列化往返（spec §7.4）。
"""

import pytest

from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many, recent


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
