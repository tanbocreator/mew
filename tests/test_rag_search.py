"""在线检索：阈值过滤、同 id 去重、Milvus 命中与 MySQL 权威源的失配处理。

真 SQLite + 假 embedder/store。Milvus 只给 id 与分数，正文永远从
MySQL 取；两边对不上时既要能继续（部分缺失），也要能报警（全缺）。
"""

import pytest

from app.config import settings
from app.models import KnowledgeChunk
from app.rag.embedding import EmbeddingError
from app.rag.search import RagInconsistentError, search_faq
from app.rag.vector_store import RagNotReadyError, VectorHit


class FakeEmbedder:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    async def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text):
        self.calls.append(text)
        if self.error:
            raise self.error
        return [1.0, 0.0]

    async def warmup(self):
        pass

    async def close(self):
        pass


class FakeStore:
    def __init__(self, hits=(), error=None):
        self.hits = list(hits)
        self.error = error
        self.searched = []

    async def ensure_collection(self):
        pass

    async def upsert(self, items):
        pass

    async def search(self, vector, *, limit, expr=None):
        self.searched.append((vector, limit))
        if self.error:
            raise self.error
        return self.hits

    async def delete(self, ids):
        pass

    async def drop(self):
        pass

    async def close(self):
        pass


async def _seed(
    session,
    chunk_id,
    *,
    category="配送与运费",
    questions="运费标准",
    answer="满 99 元免运费，不满收 10 元。",
    section_path="配送与运费 > 运费标准",
    content_type="policy",
    is_key_clause=False,
):
    session.add(
        KnowledgeChunk(
            id=chunk_id,
            category=category,
            questions=questions,
            answer=answer,
            section_path=section_path,
            content_type=content_type,
            is_key_clause=is_key_clause,
            vectorize_status="done",
            vector_id=str(chunk_id),
        )
    )
    await session.commit()


def _boom():
    raise AssertionError("这条路径不应打开数据库")


@pytest.mark.asyncio
async def test_empty_question_returns_empty_without_calling_dependencies():
    embedder = FakeEmbedder()
    result = await search_faq(
        "  ", embedder=embedder, store=FakeStore(), session_factory=_boom
    )
    assert result == []
    assert embedder.calls == []


@pytest.mark.asyncio
async def test_passes_limit_and_threshold_filters(
    monkeypatch, sqlite_session_factory
):
    monkeypatch.setattr("app.rag.search.settings.rag_score_threshold", 0.4)
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = FakeStore(hits=[VectorHit(1, 0.9), VectorHit(2, 0.2)])
    hits = await search_faq(
        "运费多少",
        limit=2,
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    # 召回宽度由 RAG_DENSE_TOP_K 决定；`limit` 只截断最终返回条数。
    assert store.searched[0][1] == settings.rag_dense_top_k
    assert [hit.chunk_id for hit in hits] == [1]


@pytest.mark.asyncio
async def test_dedup_keeps_highest_score(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = FakeStore(hits=[VectorHit(1, 0.8), VectorHit(1, 0.95)])
    hits = await search_faq(
        "运费",
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert len(hits) == 1
    assert hits[0].score == 0.95


@pytest.mark.asyncio
async def test_partial_missing_ids_are_skipped_with_warning(
    caplog, sqlite_session_factory
):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = FakeStore(hits=[VectorHit(1, 0.9), VectorHit(99, 0.8)])
    hits = await search_faq(
        "运费",
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert [hit.chunk_id for hit in hits] == [1]
    assert "99" in caplog.text


@pytest.mark.asyncio
async def test_all_missing_raises_inconsistent(sqlite_session_factory):
    store = FakeStore(hits=[VectorHit(99, 0.9)])
    with pytest.raises(RagInconsistentError):
        await search_faq(
            "运费",
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
        )


@pytest.mark.asyncio
async def test_sorted_desc_and_metadata(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(
            session,
            1,
            category="配送与运费",
            questions="运费标准",
            answer="满 99 免运费。",
            section_path="配送与运费 > 运费标准",
            content_type="policy",
        )
        await _seed(
            session,
            2,
            category="退货",
            questions="七天无理由",
            answer="签收后 7 天内可退。",
            section_path="售后政策 > 退货 > 七天无理由",
            content_type="manual",
            is_key_clause=True,
        )

    store = FakeStore(hits=[VectorHit(1, 0.5), VectorHit(2, 0.9)])
    hits = await search_faq(
        "政策",
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert [hit.score for hit in hits] == [0.9, 0.5]
    assert hits[0].chunk_id == 2
    assert hits[0].category == "退货"
    assert hits[0].questions == "七天无理由"
    assert hits[0].answer == "签收后 7 天内可退。"
    assert hits[0].section_path == "售后政策 > 退货 > 七天无理由"
    assert hits[0].content_type == "manual"
    assert hits[0].is_key_clause is True


@pytest.mark.asyncio
async def test_embedding_failure_propagates(sqlite_session_factory):
    embedder = FakeEmbedder(error=EmbeddingError("x"))
    with pytest.raises(EmbeddingError):
        await search_faq(
            "运费",
            embedder=embedder,
            store=FakeStore(),
            session_factory=sqlite_session_factory,
        )


@pytest.mark.asyncio
async def test_store_not_ready_propagates(sqlite_session_factory):
    store = FakeStore(error=RagNotReadyError("x"))
    with pytest.raises(RagNotReadyError):
        await search_faq(
            "运费",
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
        )


@pytest.mark.asyncio
async def test_no_hits_does_not_open_db():
    hits = await search_faq(
        "运费",
        embedder=FakeEmbedder(),
        store=FakeStore(hits=[]),
        session_factory=_boom,
    )
    assert hits == []
