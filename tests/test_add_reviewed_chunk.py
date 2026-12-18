"""审核通过写回知识库：ch03 落库原语、精确去重、幂等、失败清理/保留待向量化。"""

import pytest
from sqlalchemy import select

from app.models import KnowledgeChunk
from app.rag.build import REVIEW_CATEGORY, add_reviewed_chunk
from app.rag.chunker import ChunkDraft, vector_text
from app.repositories.knowledge import insert_single_chunks


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    async def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class FakeStore:
    def __init__(self, fail_with=None):
        self.fail_with = fail_with
        self.ensure_calls = 0
        self.upserts = []

    async def ensure_collection(self):
        self.ensure_calls += 1

    async def upsert(self, items):
        if self.fail_with is not None:
            raise self.fail_with
        self.upserts.append(list(items))


async def _chunks(factory):
    async with factory() as session:
        return list(
            await session.scalars(
                select(KnowledgeChunk).order_by(KnowledgeChunk.id)
            )
        )


@pytest.mark.asyncio
async def test_new_reviewed_chunk_inserts_vectors_and_marks_done(
    sqlite_session_factory,
):
    embedder = FakeEmbedder()
    store = FakeStore()

    chunk_id, vector_id = await add_reviewed_chunk(
        question="支持货到付款吗？",
        answer="暂不支持货到付款。",
        session_factory=sqlite_session_factory,
        embedder=embedder,
        store=store,
    )

    rows = await _chunks(sqlite_session_factory)
    assert len(rows) == 1
    row = rows[0]
    assert row.id == chunk_id
    assert row.category == REVIEW_CATEGORY == "人工审核"
    assert row.questions == "支持货到付款吗？"
    assert row.answer == "暂不支持货到付款。"
    assert row.content_type == "faq"
    assert row.vectorize_status == "done"
    assert row.vector_id == str(chunk_id) == vector_id
    expected_text = vector_text("人工审核", "支持货到付款吗？", "暂不支持货到付款。")
    assert embedder.calls == [[expected_text]]
    assert len(store.upserts) == 1
    doc = store.upserts[0][0]
    assert doc.id == chunk_id
    assert doc.text == expected_text
    assert doc.category == "人工审核"
    assert doc.content_type == "faq"
    assert doc.vector == [1.0, 0.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_existing_done_chunk_is_idempotent(sqlite_session_factory):
    embedder = FakeEmbedder()
    store = FakeStore()
    kwargs = dict(
        question="支持货到付款吗？",
        answer="暂不支持货到付款。",
        session_factory=sqlite_session_factory,
        embedder=embedder,
        store=store,
    )

    first = await add_reviewed_chunk(**kwargs)
    second = await add_reviewed_chunk(**kwargs)

    assert first == second
    assert len(await _chunks(sqlite_session_factory)) == 1
    assert len(embedder.calls) == 1
    assert len(store.upserts) == 1


@pytest.mark.asyncio
async def test_existing_pending_chunk_reused_and_vectorized(
    sqlite_session_factory,
):
    draft = ChunkDraft(
        category="人工审核",
        questions="问题？",
        answer="答案",
        section_path=None,
        content_type="faq",
        is_key_clause=False,
    )
    async with sqlite_session_factory() as session:
        (pending_id,) = await insert_single_chunks(session, [draft])

    embedder = FakeEmbedder()
    store = FakeStore()
    chunk_id, vector_id = await add_reviewed_chunk(
        question="问题？",
        answer="答案",
        session_factory=sqlite_session_factory,
        embedder=embedder,
        store=store,
    )

    rows = await _chunks(sqlite_session_factory)
    assert len(rows) == 1
    assert chunk_id == pending_id == rows[0].id
    assert rows[0].vectorize_status == "done"
    assert vector_id == str(pending_id)


@pytest.mark.asyncio
async def test_upsert_failure_deletes_new_pending_and_raises(
    sqlite_session_factory,
):
    embedder = FakeEmbedder()
    store = FakeStore(fail_with=RuntimeError("milvus down"))

    with pytest.raises(RuntimeError, match="milvus down"):
        await add_reviewed_chunk(
            question="问题？",
            answer="答案",
            session_factory=sqlite_session_factory,
            embedder=embedder,
            store=store,
        )

    assert await _chunks(sqlite_session_factory) == []


@pytest.mark.asyncio
async def test_upsert_failure_keeps_reused_pending(sqlite_session_factory):
    draft = ChunkDraft(
        category="人工审核",
        questions="问题？",
        answer="答案",
        section_path=None,
        content_type="faq",
        is_key_clause=False,
    )
    async with sqlite_session_factory() as session:
        (pending_id,) = await insert_single_chunks(session, [draft])

    store = FakeStore(fail_with=RuntimeError("milvus down"))
    with pytest.raises(RuntimeError):
        await add_reviewed_chunk(
            question="问题？",
            answer="答案",
            session_factory=sqlite_session_factory,
            embedder=FakeEmbedder(),
            store=store,
        )

    rows = await _chunks(sqlite_session_factory)
    assert len(rows) == 1
    assert rows[0].id == pending_id
    assert rows[0].vectorize_status == "pending"


@pytest.mark.asyncio
async def test_mark_failure_after_upsert_keeps_new_pending(
    sqlite_session_factory, monkeypatch
):
    """upsert 已成功但 mark_vectorized 失败：不能删 pending（否则 Milvus 留孤儿向量）。"""
    async def boom(session, items):
        raise RuntimeError("mark 写库失败")

    monkeypatch.setattr("app.rag.build.mark_vectorized", boom)

    with pytest.raises(RuntimeError, match="mark 写库失败"):
        await add_reviewed_chunk(
            question="问题？",
            answer="答案",
            session_factory=sqlite_session_factory,
            embedder=FakeEmbedder(),
            store=FakeStore(),
        )

    rows = await _chunks(sqlite_session_factory)
    assert len(rows) == 1
    assert rows[0].vectorize_status == "pending"


@pytest.mark.asyncio
async def test_embedder_init_failure_creates_no_pending_row(
    sqlite_session_factory, monkeypatch
):
    def broken_embedder():
        raise RuntimeError("嵌入服务未配置")

    monkeypatch.setattr("app.rag.build.get_embedder", broken_embedder)

    with pytest.raises(RuntimeError, match="嵌入服务未配置"):
        await add_reviewed_chunk(
            question="问题？",
            answer="答案",
            session_factory=sqlite_session_factory,
            store=FakeStore(),
        )

    assert await _chunks(sqlite_session_factory) == []
