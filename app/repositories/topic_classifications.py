"""ch10 主题归类结果仓储（`topic_classifications`）。

一个函数一个完整短事务，写函数自带 commit（与其余仓储同规矩）。
`upsert_classifications` 按 `question_id` 幂等：已存在则更新 labels 与归类时间，
不存在则插入；任一标签非法在写库前抛 ValueError，不写半截。
"""

from collections.abc import Sequence

from sqlalchemy import exists, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import LowConfidenceQuestion, TopicClassification
from app.topics.taxonomy import LABELS, validate_labels


def _unclassified_condition():
    return ~exists(
        select(TopicClassification.id).where(
            TopicClassification.question_id == LowConfidenceQuestion.id
        )
    )


async def list_unclassified(
    session: AsyncSession, limit: int = 64
) -> list[LowConfidenceQuestion]:
    """池内尚未归类的低置信度问题，按 id 升序取至多 limit 条。"""
    stmt = (
        select(LowConfidenceQuestion)
        .where(_unclassified_condition())
        .order_by(LowConfidenceQuestion.id)
        .limit(limit)
    )
    return list(await session.scalars(stmt))


async def count_unclassified(session: AsyncSession) -> int:
    return int(
        await session.scalar(
            select(func.count())
            .select_from(LowConfidenceQuestion)
            .where(_unclassified_condition())
        )
        or 0
    )


async def upsert_classifications(
    session: AsyncSession,
    rows: Sequence[tuple[int, Sequence[str]]],
) -> int:
    """批量写归类结果（按 question_id 幂等）；返回写入条数。"""
    prepared: list[tuple[int, list[str]]] = []
    for question_id, labels in rows:
        prepared.append((int(question_id), validate_labels(labels)))
    if not prepared:
        return 0

    ids = [question_id for question_id, _ in prepared]
    existing_rows = list(
        await session.scalars(
            select(TopicClassification).where(
                TopicClassification.question_id.in_(ids)
            )
        )
    )
    existing = {row.question_id: row for row in existing_rows}
    for question_id, labels in prepared:
        row = existing.get(question_id)
        if row is None:
            row = TopicClassification(question_id=question_id, labels=labels)
            session.add(row)
            existing[question_id] = row
        else:
            row.labels = labels
            row.classified_at = func.now()
    await session.commit()
    return len(prepared)


async def distribution(session: AsyncSession) -> dict:
    """按 17 类顺序统计各类目命中数（多标签一条计多次）+ 已归类/未归类数。"""
    counts = {label: 0 for label in LABELS}
    total = 0
    labels_column = await session.scalars(select(TopicClassification.labels))
    for labels in labels_column:
        total += 1
        for label in labels or []:
            if label in counts:
                counts[label] += 1
    unclassified = await count_unclassified(session)
    return {
        "total_classified": total,
        "unclassified": unclassified,
        "counts": counts,
    }
