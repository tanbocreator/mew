"""工单仓储：建单、生成工单号（spec §6.5）。

工单号 = T + YYYYMMDD + 3 位当天序号（如 T20261014008），序号取
当天已有单数 + 1。并发下可能撞号——ticket_no 是主键，靠唯一约束
兜底，撞了 rollback 后重试一次。

命名：本层叫 insert_ticket 不叫 create_ticket——后者是 Task 7 那个
工具函数的名字，同模块里 import 进来再定义会互相遮蔽。

与 conversations.py 同一规矩：写函数自带 commit，一个调用一个完整
短事务。
"""

from datetime import date

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Ticket

# 撞号最多重试一次（spec §6.5）：两次都撞说明不是并发窗口里的偶发，
# 是更硬的故障，抛出去让上层（工具 runner）走它的错误回灌。
RETRY_ATTEMPTS = 2


async def next_ticket_no(session: AsyncSession) -> str:
    """生成下一个工单号：T + YYYYMMDD + 3 位当天序号。

    序号 = 当天已有单数 + 1。只数当天（LIKE 前缀过滤）——昨天的单
    不占今天的号，跨天自动从 001 重新起。
    """
    prefix = "T" + date.today().strftime("%Y%m%d")
    count = await session.scalar(
        select(func.count())
        .select_from(Ticket)
        .where(Ticket.ticket_no.like(f"{prefix}%"))
    )
    return prefix + f"{count + 1:03d}"


async def insert_ticket(
    session: AsyncSession, *, conversation_id: int, description: str, ticket_type: str
) -> str:
    """插一张工单并返回工单号；status 不传，由模型 Python 侧默认「待处理」。

    撞号路径：两个并发请求数出同一个序号，后 commit 的那个被唯一
    约束拦下。此时必须先 rollback——失败的 commit 把 session 留在
    失败态，不滚掉就重试，第二次 add/commit 会连着炸。
    """
    for attempt in range(RETRY_ATTEMPTS):
        ticket_no = await next_ticket_no(session)
        session.add(
            Ticket(
                ticket_no=ticket_no,
                conversation_id=conversation_id,
                description=description,
                ticket_type=ticket_type,
            )
        )
        try:
            await session.commit()
            return ticket_no
        except IntegrityError:
            await session.rollback()
            if attempt == RETRY_ATTEMPTS - 1:
                raise
