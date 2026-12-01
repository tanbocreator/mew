"""多查询检索：跨查询 RRF 去重、一次回填、一次重排、部分失败。

真 SQLite + 假 embedder/store/reranker。Milvus 仍只给 id 与名次；正文从
MySQL 回填；重排只看回填后的权威正文。
"""

import pytest

from app.models import KnowledgeChunk
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk, retrieve_multi
from app.rag.vector_store import VectorHit


class FakeEmbedder:
    def __init__(self, failing=()):
        self.calls = []
        self.failing = set(failing)

    async def embed_query(self, text):
        self.calls.append(text)
        if text in self.failing:
            raise RuntimeError(f"嵌入失败：{text}")
        return [1.0, 0.0]

    async def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def warmup(self):
        pass

    async def close(self):
        pass


class MultiStore:
    def __init__(self, by_query):
        self.by_query = by_query
        self.hybrid_calls = []

    async def hybrid_search(
        self, vector, query_text, *, limit, rrf_k, expr=None
    ):
        self.hybrid_calls.append(
            {
                "vector": vector,
                "query_text": query_text,
                "limit": limit,
                "rrf_k": rrf_k,
                "expr": expr,
            }
        )
        return list(self.by_query.get(query_text, []))


class FakeReranker:
    def __init__(self, scores=None):
        self.scores = scores
        self.calls = []

    async def score(self, query, passages):
        self.calls.append({"query": query, "passages": list(passages)})
        return (
            list(self.scores)
            if self.scores is not None
            else [0.1 for _ in passages]
        )


def _chunk(chunk_id: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=1.0,
        rerank_score=None,
        category="退货政策",
        questions=f"问{chunk_id}",
        answer=f"答{chunk_id}",
        section_path="退货政策",
        content_type="policy",
        is_key_clause=False,
    )


async def _seed(session, chunk_id):
    session.add(
        KnowledgeChunk(
            id=chunk_id,
            category="退货政策",
            questions=f"问{chunk_id}",
            answer=f"答{chunk_id}",
            section_path="退货政策",
            content_type="policy",
            is_key_clause=False,
            vectorize_status="done",
            vector_id=str(chunk_id),
        )
    )
    await session.commit()


@pytest.mark.asyncio
async def test_empty_queries_return_empty():
    result = await retrieve_multi([], plan=QueryPlan("原问题", []))

    assert result == []


@pytest.mark.asyncio
async def test_multi_query_rrf_merges_and_dedupes(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        for chunk_id in (1, 2, 3):
            await _seed(session, chunk_id)

    store = MultiStore(
        {
            "查询A": [VectorHit(1, 0.9), VectorHit(2, 0.8)],
            "查询B": [VectorHit(2, 0.7), VectorHit(3, 0.6)],
        }
    )
    reranker = FakeReranker(scores=[0.5, 0.5, 0.5])

    hits = await retrieve_multi(
        ["查询A", "查询B"],
        plan=QueryPlan("查询A", []),
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
        reranker=reranker,
    )

    # 2 在两条查询里都出现，合并分最高；1 与 3 只出现一次，1 名次更前。
    assert [hit.chunk_id for hit in hits] == [2, 1, 3]
    assert len(store.hybrid_calls) == 2
    assert len(reranker.calls) == 1
    assert reranker.calls[0]["query"] == "查询A"


@pytest.mark.asyncio
async def test_canonical_bm25_has_keywords_expansions_do_not():
    store = MultiStore({"查询A\n运费": [], "查询B": []})

    await retrieve_multi(
        ["查询A", "查询B"],
        plan=QueryPlan("查询A", ["运费"]),
        embedder=FakeEmbedder(),
        store=store,
        reranker=FakeReranker(),
    )

    texts = [call["query_text"] for call in store.hybrid_calls]
    assert texts == ["查询A\n运费", "查询B"]


@pytest.mark.asyncio
async def test_multi_query_backfills_once_and_reranks_once(monkeypatch):
    calls = []

    async def fake_backfill(raw_hits, session_factory):
        calls.append(list(raw_hits))
        return [_chunk(hit.id) for hit in raw_hits]

    monkeypatch.setattr("app.rag.retrieval._backfill", fake_backfill)

    store = MultiStore(
        {
            "查询A": [VectorHit(1, 0.9)],
            "查询B": [VectorHit(2, 0.8)],
        }
    )
    reranker = FakeReranker(scores=[0.9, 0.1])
    plan = QueryPlan("查询A", [])

    hits = await retrieve_multi(
        ["查询A", "查询B"],
        plan=plan,
        embedder=FakeEmbedder(),
        store=store,
        reranker=reranker,
    )

    assert len(calls) == 1
    assert len(reranker.calls) == 1
    assert reranker.calls[0]["query"] == plan.canonical
    assert [hit.chunk_id for hit in hits] == [1, 2]


@pytest.mark.asyncio
async def test_partial_query_failure_uses_successful(
    caplog, sqlite_session_factory
):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = MultiStore({"查询A": [VectorHit(1, 0.9)]})

    with caplog.at_level("WARNING"):
        hits = await retrieve_multi(
            ["查询A", "查询B"],
            plan=QueryPlan("查询A", []),
            embedder=FakeEmbedder(failing={"查询B"}),
            store=store,
            session_factory=sqlite_session_factory,
            reranker=FakeReranker(),
        )

    assert [hit.chunk_id for hit in hits] == [1]
    assert "查询B" in caplog.text


@pytest.mark.asyncio
async def test_all_query_failures_raise():
    with pytest.raises(RuntimeError, match="嵌入失败"):
        await retrieve_multi(
            ["查询A", "查询B"],
            plan=QueryPlan("查询A", []),
            embedder=FakeEmbedder(failing={"查询A", "查询B"}),
            store=MultiStore({}),
            reranker=FakeReranker(),
        )


@pytest.mark.asyncio
async def test_single_query_delegates_to_retrieve(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = MultiStore({"查询A\n运费": [VectorHit(1, 0.9)]})
    reranker = FakeReranker()

    hits = await retrieve_multi(
        ["查询A"],
        plan=QueryPlan("查询A", ["运费"]),
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
        reranker=reranker,
    )

    assert [hit.chunk_id for hit in hits] == [1]
    assert store.hybrid_calls[0]["query_text"] == "查询A\n运费"
    assert reranker.calls[0]["query"] == "查询A"
