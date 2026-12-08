"""分段摘要仓储（ch07 spec §5.4/§8.3）。

`append_and_advance` 是摘要任务唯一的完成入口：插一段、追
`conversations.summary` 投影、推 `summary_upto_msg_id` 必须原子完成。
任一步失败都回滚——锚点先动了而摘要没落，下一轮就会把没压过的消息
当成已覆盖。
"""

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Conversation, ConversationSummary


@dataclass(frozen=True)
class SummaryRow:
    """一段已落库的摘要。"""

    id: int
    conversation_id: int
    seq: int
    from_msg_id: int
    upto_msg_id: int
    content: str
    created_at: datetime | None


async def append_and_advance(
    session: AsyncSession,
    *,
    conversation_id: int,
    content: str,
    from_msg_id: int,
    upto_msg_id: int,
) -> int:
    """追加一段摘要并推进全局锚点，返回本段 seq。

    投影格式 `第N段：摘要`，首次不带前导换行。用一个短事务包住三件事；
    会话不存在抛 `ValueError`（调用方拿错了 id，不能静默写半截）。
    """
    conv = await session.get(Conversation, conversation_id)
    if conv is None:
        raise ValueError(f"会话 {conversation_id} 不存在，无法追加摘要")
    if (
        conv.summary_upto_msg_id is not None
        and upto_msg_id <= conv.summary_upto_msg_id
    ):
        # 迟到的重复触发：这段区间已经被覆盖，再追加会重复事实。
        raise ValueError(
            f"摘要区间 {from_msg_id}..{upto_msg_id} 已被覆盖"
            f"（当前到 {conv.summary_upto_msg_id}）"
        )

    try:
        current_max = await session.scalar(
            select(ConversationSummary.seq)
            .where(ConversationSummary.conversation_id == conversation_id)
            .order_by(ConversationSummary.seq.desc())
            .limit(1)
        )
        seq = (current_max or 0) + 1
        label = f"第{seq}段：{content}"
        session.add(
            ConversationSummary(
                conversation_id=conversation_id,
                seq=seq,
                from_msg_id=from_msg_id,
                upto_msg_id=upto_msg_id,
                content=content,
            )
        )
        conv.summary = f"{conv.summary}\n{label}" if conv.summary else label
        conv.summary_upto_msg_id = upto_msg_id
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    return seq


async def list_for_conversation(
    session: AsyncSession, conversation_id: int
) -> list[SummaryRow]:
    """按 seq 正序返回该会话全部分段（审计/重建用）。"""
    result = await session.scalars(
        select(ConversationSummary)
        .where(ConversationSummary.conversation_id == conversation_id)
        .order_by(ConversationSummary.seq)
    )
    return [
        SummaryRow(
            id=row.id,
            conversation_id=row.conversation_id,
            seq=row.seq,
            from_msg_id=row.from_msg_id,
            upto_msg_id=row.upto_msg_id,
            content=row.content,
            created_at=row.created_at,
        )
        for row in result
    ]


async def exists_for_conversation(
    session: AsyncSession, conversation_id: int
) -> bool:
    """侧栏「已摘要」标记：有任意一段就为真。"""
    found = await session.scalar(
        select(ConversationSummary.id)
        .where(ConversationSummary.conversation_id == conversation_id)
        .limit(1)
    )
    return found is not None
