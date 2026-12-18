"""低置信度问题池仓储（spec §6.2）。

`query_faq`（检索无命中 / 重排过低 / 自评不足）与 ch09 的 `POST /api/feedback`
（👎，source=user_feedback）把用户原话落进来，供数据飞轮归并。写函数自带
commit，与其余仓储「一个函数一个完整短事务」的规矩一致。

`source` 在写任何一行之前校验：MySQL 的 ENUM 对未知值会截成空串或
直接报错，两种失败都比一句 `ValueError` 难定位。
"""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import LowConfidenceQuestion

_ALLOWED_SOURCES = frozenset({"retrieval_low_conf", "self_check", "user_feedback"})


async def insert_low_confidence(
    session: AsyncSession,
    *,
    conversation_id: int | None,
    raw_question: str,
    source: str,
    reason: str | None,
    retrieved_chunks: list[dict] | None = None,
) -> int:
    """插一条低置信度问题，返回自增 id。"""
    if source not in _ALLOWED_SOURCES:
        raise ValueError(f"未知的低置信度来源：{source!r}")
    row = LowConfidenceQuestion(
        conversation_id=conversation_id,
        raw_question=raw_question,
        source=source,
        reason=reason,
        retrieved_chunks=retrieved_chunks,
    )
    session.add(row)
    await session.commit()
    return row.id


async def count_low_confidence(session: AsyncSession) -> int:
    """池内总行数；本章只给测试与评估断言用。"""
    return int(
        await session.scalar(select(func.count()).select_from(LowConfidenceQuestion))
        or 0
    )
