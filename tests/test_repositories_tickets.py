"""工单仓储：建单、工单号生成与撞号重试。

工单号 = T + YYYYMMDD + 3 位当天序号（spec §6.5），序号取当天已有
单数 + 1；并发下可能撞号，由 ticket_no 主键唯一约束兜底，撞了
rollback 后重试一次。
"""

import re
from datetime import date

import pytest

from app.models import Ticket
from app.repositories.conversations import create_conversation
from app.repositories.tickets import insert_ticket, next_ticket_no


@pytest.mark.asyncio
async def test_insert_ticket_returns_ticket_no_and_defaults_pending(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    ticket_no = await insert_ticket(
        sqlite_session, conversation_id=cid, description="快递三天没动", ticket_type="投诉"
    )
    assert re.fullmatch(r"T\d{8}\d{3}", ticket_no)
    # 默认状态必须落在「待处理」：工具不传状态，靠模型层 Python 侧默认值
    ticket = await sqlite_session.get(Ticket, ticket_no)
    assert ticket.status == "待处理"
    assert ticket.ticket_type == "投诉"
    assert ticket.conversation_id == cid


@pytest.mark.asyncio
async def test_ticket_no_is_sequential_within_a_day(sqlite_session):
    """同一天内工单号序号递增：001、002……序号从当天单数推导。"""
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    first = await insert_ticket(
        sqlite_session, conversation_id=cid, description="一", ticket_type="咨询"
    )
    second = await insert_ticket(
        sqlite_session, conversation_id=cid, description="二", ticket_type="咨询"
    )
    prefix = "T" + date.today().strftime("%Y%m%d")
    assert first == prefix + "001"
    assert second == prefix + "002"


@pytest.mark.asyncio
async def test_next_ticket_no_counts_only_today(sqlite_session):
    """序号只数当天的单：别的日期的工单不占今天的号。"""
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    sqlite_session.add(
        Ticket(
            ticket_no="T19990101001",
            conversation_id=cid,
            description="昨天的单",
            ticket_type="咨询",
        )
    )
    await sqlite_session.commit()
    assert await next_ticket_no(sqlite_session) == (
        "T" + date.today().strftime("%Y%m%d") + "001"
    )


@pytest.mark.asyncio
async def test_insert_ticket_retries_once_on_collision(
    sqlite_session, sqlite_session_factory, monkeypatch
):
    """撞号重试一次：并发窗口里另一个请求先占了同一个号（spec §6.5）。

    撞号后必须先 rollback 再重试——session 在失败的 commit 之后处于
    失败态，不 rollback 第二次尝试会连着炸。用 monkeypatch 模拟
    「本 session 数号之后、commit 之前，另一个请求把号抢了」。
    """
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    first_no = "T" + date.today().strftime("%Y%m%d") + "001"
    # 另一个「并发请求」先把 001 落库（fresh session，模拟另一个进程）
    async with sqlite_session_factory() as other:
        other.add(
            Ticket(
                ticket_no=first_no,
                conversation_id=cid,
                description="并发占位",
                ticket_type="咨询",
            )
        )
        await other.commit()

    real_next = next_ticket_no
    calls = {"n": 0}

    async def stale_then_real(session):
        # 第一次假装并发窗口还没结束：仍数出 001 → commit 撞唯一约束
        if calls["n"] == 0:
            calls["n"] += 1
            return first_no
        return await real_next(session)

    monkeypatch.setattr("app.repositories.tickets.next_ticket_no", stale_then_real)

    ticket_no = await insert_ticket(
        sqlite_session, conversation_id=cid, description="快递三天没动", ticket_type="投诉"
    )
    assert ticket_no == "T" + date.today().strftime("%Y%m%d") + "002"
