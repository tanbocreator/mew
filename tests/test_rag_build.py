"""知识库构建：文档/FAQ/挖掘三源合流、去重、可恢复向量化与 reset 顺序。

真 SQLite + 假嵌入 + 假向量库：测的是编排逻辑（谁先谁后、哪些写库），
Milvus 与嵌入上游的真实行为分别由 smoke 脚本与评估脚本覆盖。
"""

import pytest
from sqlalchemy import select

from app.models import Faq, KnowledgeChunk, QaExtractionStaging
from app.rag.build import build_knowledge, vectorize_pending
from app.rag.chunker import ChunkDraft, vector_text
from app.rag.vector_store import VectorDocument
from app.repositories.knowledge import (
    StagingDraft,
    insert_single_chunks,
    insert_staging_rows,
    set_staging_status,
)


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    async def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def embed_query(self, text):
        return [1.0, 0.0, 0.0, 0.0]

    async def warmup(self):
        pass

    async def close(self):
        pass


class FakeStore:
    def __init__(self, fail_upsert_at=None, fail_with=None):
        self.fail_upsert_at = fail_upsert_at
        self.fail_with = fail_with
        self.upserts = []
        self.ensure_calls = 0
        self.events = []

    async def ensure_collection(self):
        self.ensure_calls += 1

    async def upsert(self, items):
        self.upserts.append(list(items))
        if self.fail_with is not None:
            raise self.fail_with
        if self.fail_upsert_at == len(self.upserts):
            raise RuntimeError("模拟中断")

    async def search(self, vector, *, limit, expr=None):
        return []

    async def bm25_search(self, query_text, *, limit, expr=None):
        return []

    async def hybrid_search(self, vector, query_text, *, limit, rrf_k, expr=None):
        return []

    async def delete(self, ids):
        pass

    async def drop(self):
        self.events.append("drop")

    async def close(self):
        pass


def _draft(question: str, answer: str = "答案", category: str = "测试") -> ChunkDraft:
    return ChunkDraft(
        category=category,
        questions=question,
        answer=answer,
        section_path=None,
        content_type="faq",
        is_key_clause=False,
    )


@pytest.mark.asyncio
async def test_build_documents_faq_and_staging_create_pending(
    tmp_path, sqlite_session_factory
):
    (tmp_path / "退货.md").write_text("# 退货政策\n七天无理由。", encoding="utf-8")
    async with sqlite_session_factory() as session:
        session.add(
            Faq(
                question="发票怎么开？",
                answer="确认收货后 3 个工作日。",
                category="支付",
            )
        )
        await session.commit()
        await insert_staging_rows(
            session,
            batch_no="qa_x",
            rows=[StagingDraft("conversation:1", "怎么换货？", "7 天内可换。")],
        )
        staging = (await session.scalars(select(QaExtractionStaging))).one()
        await set_staging_status(session, [(staging.id, "kept")])

    embedder, store = FakeEmbedder(), FakeStore()
    report = await build_knowledge(
        knowledge_dir=tmp_path,
        embedder=embedder,
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert report.documents == 1
    assert report.chunks_created == 3
    assert report.chunks_vectorized == 3
    assert report.chunks_pending == 0
    async with sqlite_session_factory() as session:
        rows = list(await session.scalars(select(KnowledgeChunk)))
    assert len(rows) == 3
    assert all(
        r.vectorize_status == "done" and r.vector_id == str(r.id) for r in rows
    )

    # 写进 Milvus 的必须是完整文档：text 与 dense 同源，元数据透传。
    documents = store.upserts[0]
    assert all(isinstance(document, VectorDocument) for document in documents)
    by_id = {row.id: row for row in rows}
    for document in documents:
        row = by_id[document.id]
        assert document.text == vector_text(row.category, row.questions, row.answer)
        assert document.category == row.category
        assert document.content_type == row.content_type


@pytest.mark.asyncio
async def test_rerun_is_idempotent(tmp_path, sqlite_session_factory):
    (tmp_path / "退货.md").write_text("# 退货政策\n七天无理由。", encoding="utf-8")

    kwargs = {
        "knowledge_dir": tmp_path,
        "session_factory": sqlite_session_factory,
    }
    first = await build_knowledge(embedder=FakeEmbedder(), store=FakeStore(), **kwargs)
    second = await build_knowledge(embedder=FakeEmbedder(), store=FakeStore(), **kwargs)

    assert first.chunks_created == 1
    assert second.chunks_created == 0
    assert second.chunks_skipped >= 1
    async with sqlite_session_factory() as session:
        assert len(list(await session.scalars(select(KnowledgeChunk)))) == 1


@pytest.mark.asyncio
async def test_dry_run_writes_nothing(tmp_path):
    (tmp_path / "a.md").write_text("# 标题\n正文。", encoding="utf-8")

    def _boom():
        raise AssertionError("dry-run 不应打开数据库")

    report = await build_knowledge(
        knowledge_dir=tmp_path, dry_run=True, session_factory=_boom
    )

    assert report.documents == 1
    assert report.chunks_created > 0
    assert report.chunks_vectorized == 0


@pytest.mark.asyncio
async def test_vectorize_only_does_not_reinsert(tmp_path, sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await insert_single_chunks(session, [_draft("问1")])

    store = FakeStore()
    report = await build_knowledge(
        knowledge_dir=tmp_path,
        vectorize_only=True,
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert report.chunks_created == 0
    assert report.chunks_vectorized == 1
    assert store.ensure_calls >= 1
    async with sqlite_session_factory() as session:
        rows = list(await session.scalars(select(KnowledgeChunk)))
    assert len(rows) == 1
    assert rows[0].vectorize_status == "done"


@pytest.mark.asyncio
async def test_interrupted_vectorize_leaves_pending_and_resumes(
    sqlite_session_factory,
):
    async with sqlite_session_factory() as session:
        await insert_single_chunks(
            session, [_draft("问1"), _draft("问2"), _draft("问3")]
        )

    with pytest.raises(RuntimeError):
        await vectorize_pending(
            embedder=FakeEmbedder(),
            store=FakeStore(fail_upsert_at=2),
            session_factory=sqlite_session_factory,
            batch_size=1,
        )

    async with sqlite_session_factory() as session:
        statuses = [
            row.vectorize_status
            for row in await session.scalars(select(KnowledgeChunk))
        ]
    assert statuses.count("done") == 1
    assert statuses.count("pending") == 2

    resumed = await vectorize_pending(
        embedder=FakeEmbedder(),
        store=FakeStore(),
        session_factory=sqlite_session_factory,
        batch_size=1,
    )
    assert resumed == 2
    async with sqlite_session_factory() as session:
        statuses = [
            row.vectorize_status
            for row in await session.scalars(select(KnowledgeChunk))
        ]
    assert statuses == ["done", "done", "done"]


@pytest.mark.asyncio
async def test_mark_failure_after_upsert_keeps_pending(
    monkeypatch, sqlite_session_factory
):
    async with sqlite_session_factory() as session:
        await insert_single_chunks(session, [_draft("问1")])

    async def boom(session, items):
        raise RuntimeError("mark 失败")

    monkeypatch.setattr("app.rag.build.mark_vectorized", boom)
    store = FakeStore()
    with pytest.raises(RuntimeError):
        await vectorize_pending(
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
        )
    assert len(store.upserts) == 1

    async with sqlite_session_factory() as session:
        row = (await session.scalars(select(KnowledgeChunk))).one()
        assert row.vectorize_status == "pending"

    monkeypatch.undo()
    await vectorize_pending(
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )
    assert len(store.upserts) == 2
    async with sqlite_session_factory() as session:
        row = (await session.scalars(select(KnowledgeChunk))).one()
        assert row.vectorize_status == "done"


@pytest.mark.asyncio
async def test_reset_drops_milvus_before_clearing_mysql(
    monkeypatch, tmp_path, sqlite_session_factory
):
    async with sqlite_session_factory() as session:
        await insert_single_chunks(session, [_draft("问1")])

    events = []
    store = FakeStore()
    store.events = events

    import app.rag.build as build_module

    original_clear = build_module.clear_chunks

    async def recording_clear(session):
        events.append("clear")
        return await original_clear(session)

    monkeypatch.setattr(build_module, "clear_chunks", recording_clear)

    await build_knowledge(
        knowledge_dir=tmp_path,
        reset=True,
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert events[:2] == ["drop", "clear"]


@pytest.mark.asyncio
async def test_build_failure_keeps_committed_document_chunks(
    tmp_path, sqlite_session_factory
):
    (tmp_path / "a.md").write_text("# 标题A\n正文A。", encoding="utf-8")
    (tmp_path / "b.md").write_text("# 标题B\n正文B。", encoding="utf-8")

    with pytest.raises(RuntimeError):
        await build_knowledge(
            knowledge_dir=tmp_path,
            embedder=FakeEmbedder(),
            store=FakeStore(fail_upsert_at=1),
            session_factory=sqlite_session_factory,
        )

    async with sqlite_session_factory() as session:
        rows = list(await session.scalars(select(KnowledgeChunk)))
    assert len(rows) == 2
    assert all(row.vectorize_status == "pending" for row in rows)


@pytest.mark.asyncio
async def test_upsert_value_error_fails_build_and_keeps_pending(
    sqlite_session_factory,
):
    """upsert 抛 ValueError（如 text 超长）时构建失败，row 留在 pending。

    「超 65535 字节」的判定本身在 `test_vector_store.py` 里用真适配器验；
    这里只验 vectorize 的状态机：异常不吞、不 mark，重跑还能接上。
    """
    async with sqlite_session_factory() as session:
        await insert_single_chunks(session, [_draft("问1")])

    store = FakeStore(
        fail_with=ValueError("chunk 1 的 text 有 65538 字节，超过上限")
    )
    with pytest.raises(ValueError):
        await vectorize_pending(
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
        )

    async with sqlite_session_factory() as session:
        row = (await session.scalars(select(KnowledgeChunk))).one()
    assert row.vectorize_status == "pending"


@pytest.mark.asyncio
async def test_dedup_skips_existing_keys(tmp_path, sqlite_session_factory):
    async with sqlite_session_factory() as session:
        session.add(
            Faq(question="发票怎么开？", answer="确认收货后 3 个工作日。", category="支付")
        )
        await session.commit()
        await insert_single_chunks(
            session,
            [_draft("发票怎么开？", "确认收货后 3 个工作日。", "支付")],
        )

    report = await build_knowledge(
        knowledge_dir=tmp_path,
        embedder=FakeEmbedder(),
        store=FakeStore(),
        session_factory=sqlite_session_factory,
    )

    assert report.chunks_created == 0
    assert report.chunks_skipped >= 1
    async with sqlite_session_factory() as session:
        rows = list(await session.scalars(select(KnowledgeChunk)))
    assert len(rows) == 1
