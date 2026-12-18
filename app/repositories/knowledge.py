"""知识库 chunk 与挖掘暂存的仓储（spec §6 / §8）。

写函数自带 `await session.commit()`，读函数不 commit——与
conversations / messages / faq 仓储同一规矩：一个函数一个完整短事务。

`KnowledgeChunk` 是权威原文，Milvus 里只有 id + 向量：
`vectorize_status` 的 pending → done 就是双写的状态机，
`pending_chunks` + `mark_vectorized` 构成「中断后可续做」的全部接口。
"""

import logging
from typing import NamedTuple, Protocol, Sequence, runtime_checkable

from sqlalchemy import delete, distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import KnowledgeChunk, QaExtractionStaging

logger = logging.getLogger(__name__)

# 暂存表 ENUM 的三个合法值。写到 ENUM 之外的字符串在 MySQL 侧会被
# 截成空串或报错，不如在这里先炸，错误信息能直指是哪一行。
_STAGING_STATUSES = frozenset({"extracted", "kept", "discarded"})


@runtime_checkable
class ChunkDraftLike(Protocol):
    """切块产物与仓储之间唯一的契约：六个属性。

    切块器（`app.rag.chunker.ChunkDraft`）、FAQ 与挖掘行都按这个形状
    传进来；仓储不 import 切块器，避免 `rag` ↔ `repositories` 反向依赖。
    """

    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool


class ChunkRow(NamedTuple):
    """检索用的精简行：只带展示与溯源需要的列，不含指针与状态。"""

    id: int
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool


class StagingDraft(NamedTuple):
    """待写入暂存表的一条抽取结果。"""

    source_ref: str | None
    question: str
    answer: str


class StagingRow(NamedTuple):
    """暂存表读出的一行（含状态，供去重状态机判断）。"""

    id: int
    batch_no: str
    source_ref: str | None
    question: str
    answer: str
    status: str


def _to_chunk_row(row: KnowledgeChunk) -> ChunkRow:
    return ChunkRow(
        id=row.id,
        category=row.category,
        questions=row.questions,
        answer=row.answer,
        section_path=row.section_path,
        content_type=row.content_type,
        is_key_clause=row.is_key_clause,
    )


def _to_staging_row(row: QaExtractionStaging) -> StagingRow:
    return StagingRow(
        id=row.id,
        batch_no=row.batch_no,
        source_ref=row.source_ref,
        question=row.question,
        answer=row.answer,
        status=row.status,
    )


async def existing_chunk_keys(
    session: AsyncSession,
) -> set[tuple[str, str, str]]:
    """全库的 `(category, questions, answer)` 三元组，构建时做精确去重。

    构建可以反复跑：同一份文档重跑不会插出重复块，靠的就是这个集合。
    """
    result = await session.execute(
        select(
            KnowledgeChunk.category,
            KnowledgeChunk.questions,
            KnowledgeChunk.answer,
        )
    )
    return {(category, questions, answer) for category, questions, answer in result}


async def existing_chunk_questions(session: AsyncSession) -> set[str]:
    """全库已有的 `questions` 列，挖掘去重时与暂存保留项合并比对。"""
    result = await session.scalars(select(KnowledgeChunk.questions))
    return set(result)


async def insert_document_chunks(
    session: AsyncSession, drafts: Sequence[ChunkDraftLike]
) -> list[int]:
    """批量插入文档切块，并按插入顺序把前后指针接起来。

    先 flush 拿自增 id，再回填 `prev/next_chunk_id`，一次 commit：
    指针依赖 id，id 依赖 INSERT，分两步是不可避免的。
    """
    if not drafts:
        return []

    rows = [
        KnowledgeChunk(
            category=draft.category,
            questions=draft.questions,
            answer=draft.answer,
            section_path=draft.section_path,
            content_type=draft.content_type,
            is_key_clause=draft.is_key_clause,
        )
        for draft in drafts
    ]
    session.add_all(rows)
    await session.flush()

    for prev, current, nxt in zip([None, *rows], rows, [*rows[1:], None]):
        current.prev_chunk_id = prev.id if prev is not None else None
        current.next_chunk_id = nxt.id if nxt is not None else None

    await session.commit()
    return [row.id for row in rows]


async def insert_single_chunks(
    session: AsyncSession, drafts: Sequence[ChunkDraftLike]
) -> list[int]:
    """批量插入互不相邻的块（FAQ 与挖掘 QA 对），不设前后指针。"""
    if not drafts:
        return []

    rows = [
        KnowledgeChunk(
            category=draft.category,
            questions=draft.questions,
            answer=draft.answer,
            section_path=draft.section_path,
            content_type=draft.content_type,
            is_key_clause=draft.is_key_clause,
        )
        for draft in drafts
    ]
    session.add_all(rows)
    await session.commit()
    return [row.id for row in rows]


async def find_chunk_by_key(
    session: AsyncSession,
    *,
    category: str,
    questions: str,
    answer: str,
) -> tuple[int, str | None, str] | None:
    """按 `(category, questions, answer)` 精确查一行，返回 `(id, vector_id, 状态)`。"""
    row = await session.scalar(
        select(KnowledgeChunk)
        .where(KnowledgeChunk.category == category)
        .where(KnowledgeChunk.questions == questions)
        .where(KnowledgeChunk.answer == answer)
        .limit(1)
    )
    if row is None:
        return None
    return row.id, row.vector_id, row.vectorize_status


async def pending_chunks(session: AsyncSession, limit: int) -> list[ChunkRow]:
    """按 id 升序取待向量化的块——最老的先做，续做时顺序可复现。"""
    rows = await session.scalars(
        select(KnowledgeChunk)
        .where(KnowledgeChunk.vectorize_status == "pending")
        .order_by(KnowledgeChunk.id)
        .limit(limit)
    )
    return [_to_chunk_row(row) for row in rows]


async def mark_vectorized(
    session: AsyncSession, items: Sequence[tuple[int, str]]
) -> None:
    """把 `(chunk_id, vector_id)` 成对标成已向量化。

    行缺失只 warning 不抛：构建过程中库被人清过也会走到这里，
    让整批因为一行消失而回滚，比跳过它更糟。
    """
    if not items:
        return

    for chunk_id, vector_id in items:
        row = await session.get(KnowledgeChunk, chunk_id)
        if row is None:
            logger.warning("mark_vectorized: chunk %s 不存在，跳过", chunk_id)
            continue
        row.vector_id = vector_id
        row.vectorize_status = "done"
    await session.commit()


async def get_chunks_by_ids(
    session: AsyncSession, ids: Sequence[int]
) -> list[ChunkRow]:
    """按入参 id 的顺序返回行；库里不存在的 id 直接跳过。

    检索结果来自 Milvus，顺序就是相似度顺序——必须按入参重排，
    不能按数据库返回的顺序（那是主键顺序，与相似度无关）。
    """
    if not ids:
        return []

    rows = await session.scalars(
        select(KnowledgeChunk).where(KnowledgeChunk.id.in_(ids))
    )
    by_id = {row.id: _to_chunk_row(row) for row in rows}
    return [by_id[chunk_id] for chunk_id in ids if chunk_id in by_id]


async def clear_chunks(session: AsyncSession) -> int:
    """清空整张知识表（`--reset` 专用），返回删除行数。"""
    result = await session.execute(delete(KnowledgeChunk))
    await session.commit()
    return result.rowcount


async def delete_chunks_by_ids(
    session: AsyncSession, ids: Sequence[int]
) -> int:
    """按 id 删除块，返回实际删除行数。"""
    if not ids:
        return 0
    result = await session.execute(
        delete(KnowledgeChunk).where(KnowledgeChunk.id.in_(ids))
    )
    await session.commit()
    return result.rowcount


async def count_pending(session: AsyncSession) -> int:
    return await session.scalar(
        select(func.count())
        .select_from(KnowledgeChunk)
        .where(KnowledgeChunk.vectorize_status == "pending")
    )


async def count_chunks(session: AsyncSession) -> int:
    return await session.scalar(
        select(func.count()).select_from(KnowledgeChunk)
    )


async def insert_staging_rows(
    session: AsyncSession, *, batch_no: str, rows: Sequence[StagingDraft]
) -> int:
    """把一批抽取结果写成 `extracted`，返回写入条数。"""
    if not rows:
        return 0

    session.add_all(
        [
            QaExtractionStaging(
                batch_no=batch_no,
                source_ref=row.source_ref,
                question=row.question,
                answer=row.answer,
                status="extracted",
            )
            for row in rows
        ]
    )
    await session.commit()
    return len(rows)


async def extracted_staging_rows(session: AsyncSession) -> list[StagingRow]:
    """所有等待去重的抽取行，按 id 升序。"""
    rows = await session.scalars(
        select(QaExtractionStaging)
        .where(QaExtractionStaging.status == "extracted")
        .order_by(QaExtractionStaging.id)
    )
    return [_to_staging_row(row) for row in rows]


async def kept_staging_rows(session: AsyncSession) -> list[StagingRow]:
    """所有去重后保留的抽取行，按 id 升序。"""
    rows = await session.scalars(
        select(QaExtractionStaging)
        .where(QaExtractionStaging.status == "kept")
        .order_by(QaExtractionStaging.id)
    )
    return [_to_staging_row(row) for row in rows]


async def set_staging_status(
    session: AsyncSession, updates: Sequence[tuple[int, str]]
) -> None:
    """批量改状态。非法状态值在改任何一行之前就抛 `ValueError`。"""
    for _, status in updates:
        if status not in _STAGING_STATUSES:
            raise ValueError(
                f"非法暂存状态 {status!r}，只允许 {sorted(_STAGING_STATUSES)}"
            )

    if not updates:
        return

    for row_id, status in updates:
        row = await session.get(QaExtractionStaging, row_id)
        if row is None:
            logger.warning("set_staging_status: 暂存行 %s 不存在，跳过", row_id)
            continue
        row.status = status
    await session.commit()


async def mined_source_refs(session: AsyncSession) -> set[str]:
    """已经挖过（不论保留还是丢弃）的来源标识，用于跳过历史会话。"""
    result = await session.scalars(
        select(QaExtractionStaging.source_ref)
        .where(QaExtractionStaging.source_ref.is_not(None))
        .distinct()
    )
    return set(result)
