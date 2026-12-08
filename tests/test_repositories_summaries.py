"""分段摘要仓储：插行 + 追投影 + 推锚点必须是一个事务（ch07 spec §8.3）。"""

import pytest

from app.models import Conversation
from app.repositories.conversations import create_conversation
from app.repositories.summaries import (
    append_and_advance,
    exists_for_conversation,
    list_for_conversation,
)


@pytest.mark.asyncio
async def test_append_and_advance_updates_projection_and_anchor(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")

    seq = await append_and_advance(
        sqlite_session,
        conversation_id=cid,
        content="用户问过订单 1001",
        from_msg_id=10,
        upto_msg_id=20,
    )

    conv = await sqlite_session.get(Conversation, cid)
    assert seq == 1
    assert conv.summary == "第1段：用户问过订单 1001"
    assert conv.summary_upto_msg_id == 20
    rows = await list_for_conversation(sqlite_session, cid)
    assert [(r.seq, r.from_msg_id, r.upto_msg_id) for r in rows] == [(1, 10, 20)]


@pytest.mark.asyncio
async def test_second_append_appends_projection(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    await append_and_advance(
        sqlite_session,
        conversation_id=cid,
        content="第一段",
        from_msg_id=1,
        upto_msg_id=2,
    )

    seq = await append_and_advance(
        sqlite_session,
        conversation_id=cid,
        content="第二段",
        from_msg_id=3,
        upto_msg_id=4,
    )

    conv = await sqlite_session.get(Conversation, cid)
    assert seq == 2
    assert conv.summary == "第1段：第一段\n第2段：第二段"
    assert conv.summary_upto_msg_id == 4


@pytest.mark.asyncio
async def test_append_rejects_already_covered_range(sqlite_session):
    """迟到的重复触发不能追加一段覆盖同一区间的摘要。"""
    cid = await create_conversation(sqlite_session, user_id="u1")
    await append_and_advance(
        sqlite_session,
        conversation_id=cid,
        content="第一段",
        from_msg_id=1,
        upto_msg_id=20,
    )

    with pytest.raises(ValueError, match="覆盖"):
        await append_and_advance(
            sqlite_session,
            conversation_id=cid,
            content="重复段",
            from_msg_id=1,
            upto_msg_id=20,
        )

    rows = await list_for_conversation(sqlite_session, cid)
    assert [row.content for row in rows] == ["第一段"]


@pytest.mark.asyncio
async def test_append_unknown_conversation_raises(sqlite_session):
    with pytest.raises(ValueError, match="不存在"):
        await append_and_advance(
            sqlite_session,
            conversation_id=9999,
            content="x",
            from_msg_id=1,
            upto_msg_id=2,
        )


@pytest.mark.asyncio
async def test_exists_for_conversation(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    assert await exists_for_conversation(sqlite_session, cid) is False

    await append_and_advance(
        sqlite_session,
        conversation_id=cid,
        content="x",
        from_msg_id=1,
        upto_msg_id=2,
    )

    assert await exists_for_conversation(sqlite_session, cid) is True
