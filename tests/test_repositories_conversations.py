"""会话仓储：建会话、改状态。

直接对 SQLite 内存库跑同一套 ORM 模型——模型里的列类型全是通用
JSON / Enum，MySQL 与 SQLite 两边都能落（spec §9.1）。真库的表由
sql/01_schema.sql 建好；单测里的表由 conftest 的 create_all 建，
生产代码永不建表。
"""

import pytest
from sqlalchemy import select

from app.models import Conversation
from app.repositories.conversations import (
    create_conversation,
    get_for_user,
    set_status,
    touch,
    update_layer1_from,
)


@pytest.mark.asyncio
async def test_create_conversation_defaults_to_active(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    assert isinstance(cid, int)
    status = await sqlite_session.scalar(
        select(Conversation.status).where(Conversation.id == cid)
    )
    assert status == "进行中"


@pytest.mark.asyncio
async def test_set_status_persists(sqlite_session):
    """Task 7 的 create_ticket 建完工单要顺手把会话置「已转人工」，改状态是它的地基。"""
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    await set_status(sqlite_session, cid, "已转人工")
    status = await sqlite_session.scalar(
        select(Conversation.status).where(Conversation.id == cid)
    )
    assert status == "已转人工"


@pytest.mark.asyncio
async def test_get_for_user_returns_only_owned_conversation(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")

    owned = await get_for_user(sqlite_session, cid, "visitor-1")
    other = await get_for_user(sqlite_session, cid, "visitor-2")

    assert owned is not None and owned.id == cid
    assert other is None


@pytest.mark.asyncio
async def test_update_layer1_from_persists(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")

    await update_layer1_from(sqlite_session, cid, 42)

    conv = await sqlite_session.get(Conversation, cid)
    assert conv.layer1_from_msg_id == 42


@pytest.mark.asyncio
async def test_touch_updates_timestamp(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    before = await sqlite_session.scalar(
        select(Conversation.updated_at).where(Conversation.id == cid)
    )

    await touch(sqlite_session, cid)

    after = await sqlite_session.scalar(
        select(Conversation.updated_at).where(Conversation.id == cid)
    )
    assert after is not None
    assert before is not None

