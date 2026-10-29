"""知识库两张表的仓储：切块落库、待向量化队列、挖掘暂存状态机。

直连 SQLite 内存库跑同一套 ORM 模型（与 conversations / messages / faq
仓储同一规矩）。draft 用 `SimpleNamespace` 造，不依赖尚未实现的
`ChunkDraft`——仓储只按 `ChunkDraftLike` 协议读六个属性。
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.models import KnowledgeChunk
from app.repositories.knowledge import (
    StagingDraft,
    clear_chunks,
    count_chunks,
    count_pending,
    delete_chunks_by_ids,
    existing_chunk_keys,
    existing_chunk_questions,
    extracted_staging_rows,
    get_chunks_by_ids,
    insert_document_chunks,
    insert_single_chunks,
    insert_staging_rows,
    kept_staging_rows,
    mark_vectorized,
    mined_source_refs,
    pending_chunks,
    set_staging_status,
)


def _draft(question: str, answer: str = "答案") -> SimpleNamespace:
    return SimpleNamespace(
        category="测试",
        questions=question,
        answer=answer,
        section_path=None,
        content_type="faq",
        is_key_clause=False,
    )


@pytest.mark.asyncio
async def test_insert_document_chunks_sets_neighbor_pointers(sqlite_session):
    ids = await insert_document_chunks(
        sqlite_session, [_draft("问1"), _draft("问2"), _draft("问3")]
    )
    rows = list(
        await sqlite_session.scalars(
            select(KnowledgeChunk).order_by(KnowledgeChunk.id)
        )
    )
    assert [r.id for r in rows] == ids
    assert [r.prev_chunk_id for r in rows] == [None, ids[0], ids[1]]
    assert [r.next_chunk_id for r in rows] == [ids[1], ids[2], None]
    assert all(r.vectorize_status == "pending" for r in rows)


@pytest.mark.asyncio
async def test_insert_single_chunks_has_no_pointers(sqlite_session):
    ids = await insert_single_chunks(sqlite_session, [_draft("问1"), _draft("问2")])
    rows = list(
        await sqlite_session.scalars(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.id.in_(ids))
            .order_by(KnowledgeChunk.id)
        )
    )
    assert [r.prev_chunk_id for r in rows] == [None, None]
    assert [r.next_chunk_id for r in rows] == [None, None]


@pytest.mark.asyncio
async def test_existing_chunk_keys_and_questions(sqlite_session):
    await insert_single_chunks(
        sqlite_session, [_draft("问1", "答1"), _draft("问2", "答2")]
    )
    keys = await existing_chunk_keys(sqlite_session)
    assert keys == {("测试", "问1", "答1"), ("测试", "问2", "答2")}
    assert await existing_chunk_questions(sqlite_session) == {"问1", "问2"}


@pytest.mark.asyncio
async def test_pending_chunks_are_oldest_first_and_mark_done(sqlite_session):
    ids = await insert_single_chunks(sqlite_session, [_draft("问1"), _draft("问2")])

    await mark_vectorized(sqlite_session, [(ids[0], str(ids[0]))])

    pending = await pending_chunks(sqlite_session, 10)
    assert [row.id for row in pending] == [ids[1]]

    # ChunkRow 不含 vector_id / 状态列，用 ORM 查真值
    done = await sqlite_session.get(KnowledgeChunk, ids[0])
    assert done.vector_id == str(ids[0])
    assert done.vectorize_status == "done"


@pytest.mark.asyncio
async def test_get_chunks_by_ids_preserves_input_order(sqlite_session):
    ids = await insert_single_chunks(
        sqlite_session, [_draft("问1", "答1"), _draft("问2", "答2"), _draft("问3", "答3")]
    )
    rows = await get_chunks_by_ids(sqlite_session, [ids[2], ids[0]])
    assert [r.id for r in rows] == [ids[2], ids[0]]
    assert [r.questions for r in rows] == ["问3", "问1"]


@pytest.mark.asyncio
async def test_count_clear_and_delete(sqlite_session):
    ids = await insert_single_chunks(
        sqlite_session, [_draft("问1"), _draft("问2"), _draft("问3")]
    )
    assert await count_chunks(sqlite_session) == 3
    assert await count_pending(sqlite_session) == 3

    assert await delete_chunks_by_ids(sqlite_session, [ids[0]]) == 1
    assert await count_chunks(sqlite_session) == 2

    assert await clear_chunks(sqlite_session) == 2
    assert await count_chunks(sqlite_session) == 0


@pytest.mark.asyncio
async def test_staging_insert_status_and_source_refs(sqlite_session):
    inserted = await insert_staging_rows(
        sqlite_session,
        batch_no="qa_1",
        rows=[StagingDraft("conversation:1", "问", "答")],
    )
    assert inserted == 1

    extracted = await extracted_staging_rows(sqlite_session)
    assert [(r.batch_no, r.source_ref, r.question, r.answer, r.status) for r in extracted] == [
        ("qa_1", "conversation:1", "问", "答", "extracted")
    ]

    await set_staging_status(sqlite_session, [(extracted[0].id, "kept")])
    assert [r.id for r in await kept_staging_rows(sqlite_session)] == [extracted[0].id]
    assert await extracted_staging_rows(sqlite_session) == []
    assert await mined_source_refs(sqlite_session) == {"conversation:1"}


@pytest.mark.asyncio
async def test_set_staging_status_rejects_unknown_status(sqlite_session):
    await insert_staging_rows(
        sqlite_session, batch_no="qa_1", rows=[StagingDraft("conversation:1", "问", "答")]
    )
    row = (await extracted_staging_rows(sqlite_session))[0]
    with pytest.raises(ValueError):
        await set_staging_status(sqlite_session, [(row.id, "done")])


def test_schema_sql_contains_both_tables():
    text = Path("sql/03_schema.sql").read_text(encoding="utf-8")
    assert "SET NAMES utf8mb4;" in text
    assert "USE mew;" in text
    assert "CREATE TABLE knowledge_chunks" in text
    assert "CREATE TABLE qa_extraction_staging" in text
    assert "ENUM('pending','done')" in text
    assert "ENUM('extracted','kept','discarded')" in text
    assert "FOREIGN KEY (prev_chunk_id)" in text
    assert "FOREIGN KEY (next_chunk_id)" in text
