"""ch09 飞轮待审队列仓储（`review_queue`）。

一个函数一个完整短事务，写函数自带 commit（与其余仓储同规矩）。
`create_and_link` / `merge_and_link` 把「gap 写入/累加」与
「low_confidence_questions.matched_review_id 回写」放在同一事务提交：
任一步失败整体回滚，原话保持 NULL 下轮重试，不会丢落点或重复处理。
"""

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import LowConfidenceQuestion, ReviewQueue


async def list_queue(
    session: AsyncSession,
    status: str | None = None,
    limit: int = 100,
) -> list[ReviewQueue]:
    """按 id 倒序（新在前）；status 为空返回全部。"""
    stmt = select(ReviewQueue).order_by(ReviewQueue.id.desc()).limit(limit)
    if status is not None:
        stmt = stmt.where(ReviewQueue.review_status == status)
    return list(await session.scalars(stmt))


async def get_gap(session: AsyncSession, gap_id: int) -> ReviewQueue | None:
    return await session.get(ReviewQueue, gap_id)


async def list_merged_raw(
    session: AsyncSession, gap_id: int
) -> list[LowConfidenceQuestion]:
    """归并到该缺口的所有用户原话，按 id 升序。"""
    rows = await session.scalars(
        select(LowConfidenceQuestion)
        .where(LowConfidenceQuestion.matched_review_id == gap_id)
        .order_by(LowConfidenceQuestion.id)
    )
    return list(rows)


async def create_gap(
    session: AsyncSession,
    *,
    normalized_question: str,
    ai_suggested_answer: str,
) -> int:
    row = ReviewQueue(
        normalized_question=normalized_question,
        ai_suggested_answer=ai_suggested_answer,
    )
    session.add(row)
    await session.commit()
    return row.id


async def increment_occurrence(session: AsyncSession, gap_id: int) -> None:
    row = await session.get(ReviewQueue, gap_id)
    if row is None:
        raise ValueError(f"review_queue 行不存在：{gap_id}")
    row.occurrence_count = (row.occurrence_count or 0) + 1
    await session.commit()


async def create_and_link(
    session: AsyncSession,
    *,
    normalized_question: str,
    ai_suggested_answer: str,
    low_confidence_id: int,
) -> int:
    """新建缺口并把原话行指向它；同一事务提交。"""
    gap = ReviewQueue(
        normalized_question=normalized_question,
        ai_suggested_answer=ai_suggested_answer,
    )
    session.add(gap)
    await session.flush()
    raw = await session.get(LowConfidenceQuestion, low_confidence_id)
    if raw is None:
        await session.rollback()
        raise ValueError(f"low_confidence_questions 行不存在：{low_confidence_id}")
    raw.matched_review_id = gap.id
    await session.commit()
    return gap.id


async def merge_and_link(
    session: AsyncSession,
    *,
    gap_id: int,
    low_confidence_id: int,
) -> bool:
    """查重命中：仅当目标仍为「待审」时累加出现次数并回写落点；同一事务提交。

    返回是否真的合并了（目标在两次 LLM 调用间被审掉/驳回 → False，调用方新建缺口）。
    """
    result = await session.execute(
        update(ReviewQueue)
        .where(ReviewQueue.id == gap_id)
        .where(ReviewQueue.review_status == "待审")
        .values(
            occurrence_count=ReviewQueue.occurrence_count + 1,
            updated_at=func.now(),
        )
        .execution_options(synchronize_session="fetch")
    )
    if result.rowcount != 1:
        await session.rollback()
        return False
    raw = await session.get(LowConfidenceQuestion, low_confidence_id)
    if raw is None:
        await session.rollback()
        raise ValueError(f"low_confidence_questions 行不存在：{low_confidence_id}")
    raw.matched_review_id = gap_id
    await session.commit()
    return True


async def mark_approved(
    session: AsyncSession,
    gap_id: int,
    *,
    approved_answer: str,
    normalized_question: str | None = None,
) -> bool:
    """仅当状态为「待审」时置「通过」；返回是否真的更新了一行（并发竞态→False）。"""
    values = {
        "review_status": "通过",
        "approved_answer": approved_answer,
        "updated_at": func.now(),
    }
    if normalized_question is not None:
        values["normalized_question"] = normalized_question
    result = await session.execute(
        update(ReviewQueue)
        .where(ReviewQueue.id == gap_id)
        .where(ReviewQueue.review_status == "待审")
        .values(**values)
        .execution_options(synchronize_session="fetch")
    )
    await session.commit()
    return result.rowcount == 1


async def mark_rejected(session: AsyncSession, gap_id: int) -> bool:
    """仅当状态为「待审」时置「驳回」；返回是否真的更新了一行（并发竞态→False）。"""
    result = await session.execute(
        update(ReviewQueue)
        .where(ReviewQueue.id == gap_id)
        .where(ReviewQueue.review_status == "待审")
        .values(review_status="驳回", updated_at=func.now())
        .execution_options(synchronize_session="fetch")
    )
    await session.commit()
    return result.rowcount == 1
