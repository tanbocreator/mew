"""四策略检索：子请求形状、回填、重排与 fail-open 边界。

真 SQLite + 假 embedder/store/reranker。Milvus 只给 id 与分数，正文
永远从 MySQL 回填；重排只在回填之后发生，看的是权威正文。
"""

import pytest

from app.config import settings
from app.models import KnowledgeChunk
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import (
    RagInconsistentError,
    RetrievedChunk,
    Strategy,
    retrieve,
)
from app.rag.vector_store import RagConfigError, VectorHit


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    async def embed_query(self, text):
        self.calls.append(text)
        return [1.0, 0.0]

    async def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def warmup(self):
        pass

    async def close(self):
        pass


class FakeStore:
    def __init__(self, *, dense=(), bm25=(), hybrid=()):
        self.dense_hits = list(dense)
        self.bm25_hits = list(bm25)
        self.hybrid_hits = list(hybrid)
        self.dense_calls = []
        self.bm25_calls = []
        self.hybrid_calls = []

    async def search(self, vector, *, limit, expr=None):
        self.dense_calls.append({"vector": vector, "limit": limit, "expr": expr})
        return self.dense_hits

    async def bm25_search(self, query_text, *, limit, expr=None):
        self.bm25_calls.append(
            {"query_text": query_text, "limit": limit, "expr": expr}
        )
        return self.bm25_hits

    async def hybrid_search(self, vector, query_text, *, limit, rrf_k, expr=None):
        self.hybrid_calls.append(
            {
                "vector": vector,
                "query_text": query_text,
                "limit": limit,
                "rrf_k": rrf_k,
                "expr": expr,
            }
        )
        return self.hybrid_hits


class FakeReranker:
    def __init__(self, scores=None, *, error=None):
        self.scores = scores
        self.error = error
        self.calls = []

    async def score(self, query, passages):
        self.calls.append({"query": query, "passages": list(passages)})
        if self.error is not None:
            raise self.error
        return (
            list(self.scores)
            if self.scores is not None
            else [0.1 for _ in passages]
        )


class ExplodingModel:
    def with_structured_output(self, *args, **kwargs):
        raise AssertionError("传入 plan 时不应再改写")


def _boom():
    raise AssertionError("这条路径不应打开数据库")


async def _seed(
    session,
    chunk_id,
    *,
    category="配送与运费",
    questions="运费标准",
    answer="满 99 元免运费。",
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


@pytest.mark.asyncio
async def test_empty_question_returns_empty_without_deps():
    embedder = FakeEmbedder()
    result = await retrieve(
        "  ",
        strategy=Strategy.DENSE,
        embedder=embedder,
        store=FakeStore(),
        session_factory=_boom,
    )
    assert result == []
    assert embedder.calls == []


@pytest.mark.asyncio
async def test_dense_uses_canonical_and_dense_top_k(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    embedder = FakeEmbedder()
    store = FakeStore(dense=[VectorHit(1, 0.9)])
    hits = await retrieve(
        "退货的钱谁出",
        strategy=Strategy.DENSE,
        plan=QueryPlan("退货运费谁承担", ["运费", "快递费"]),
        embedder=embedder,
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert embedder.calls == ["退货运费谁承担"]
    assert store.dense_calls[0]["limit"] == settings.rag_dense_top_k
    assert store.dense_calls[0]["expr"] is None
    assert [hit.chunk_id for hit in hits] == [1]


@pytest.mark.asyncio
async def test_bm25_query_includes_canonical_and_keywords(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    embedder = FakeEmbedder()
    store = FakeStore(bm25=[VectorHit(1, 0.8)])
    await retrieve(
        "退货的钱谁出",
        strategy=Strategy.BM25,
        plan=QueryPlan("退货运费谁承担", ["退货运费", "快递费"]),
        embedder=embedder,
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert store.bm25_calls[0]["query_text"] == "退货运费谁承担\n退货运费 快递费"
    assert store.bm25_calls[0]["limit"] == settings.rag_sparse_top_k
    # 纯 BM25 不许碰嵌入服务。
    assert embedder.calls == []


@pytest.mark.asyncio
async def test_hybrid_passes_rrf_k_and_fusion_limit(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = FakeStore(hybrid=[VectorHit(1, 0.7)])
    await retrieve(
        "退货运费谁承担",
        strategy=Strategy.HYBRID,
        plan=QueryPlan("退货运费谁承担", ["运费"]),
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    call = store.hybrid_calls[0]
    assert call["limit"] == settings.rag_fusion_top_k
    assert call["rrf_k"] == settings.rag_rrf_k
    assert call["query_text"] == "退货运费谁承担\n运费"


@pytest.mark.asyncio
async def test_hybrid_rerank_scores_after_backfill_and_sorts(
    sqlite_session_factory,
):
    async with sqlite_session_factory() as session:
        await _seed(session, 1, questions="问1", answer="答1")
        await _seed(session, 2, questions="问2", answer="答2")
        await _seed(session, 3, questions="问3", answer="答3")

    store = FakeStore(
        hybrid=[VectorHit(1, 0.9), VectorHit(2, 0.8), VectorHit(3, 0.7)]
    )
    reranker = FakeReranker(scores=[0.1, 0.9, 0.5])
    hits = await retrieve(
        "退货运费谁承担",
        strategy=Strategy.HYBRID_RERANK,
        plan=QueryPlan("退货运费谁承担", []),
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
        reranker=reranker,
    )

    # 回填顺序是 hybrid 的 1,2,3；重排分数把 2 顶到第一。
    assert reranker.calls[0]["query"] == "退货运费谁承担"
    assert reranker.calls[0]["passages"] == [
        "配送与运费\n问1\n答1",
        "配送与运费\n问2\n答2",
        "配送与运费\n问3\n答3",
    ]
    assert [hit.chunk_id for hit in hits] == [2, 3, 1]
    assert [hit.rerank_score for hit in hits] == [0.9, 0.5, 0.1]
    # score 仍是 RRF，不被重排分数覆盖。
    assert [hit.score for hit in hits] == [0.8, 0.7, 0.9]


@pytest.mark.asyncio
async def test_hybrid_rerank_truncates_to_top_k(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        for chunk_id in (1, 2, 3):
            await _seed(session, chunk_id)

    store = FakeStore(
        hybrid=[VectorHit(1, 0.9), VectorHit(2, 0.8), VectorHit(3, 0.7)]
    )
    hits = await retrieve(
        "问题",
        strategy=Strategy.HYBRID_RERANK,
        top_k=2,
        plan=QueryPlan("问题", []),
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
        reranker=FakeReranker(scores=[0.2, 0.9, 0.5]),
    )

    assert [hit.chunk_id for hit in hits] == [2, 3]


@pytest.mark.asyncio
async def test_rerank_inference_error_falls_back_to_hybrid(
    caplog, sqlite_session_factory
):
    async with sqlite_session_factory() as session:
        for chunk_id in (1, 2, 3):
            await _seed(session, chunk_id)

    store = FakeStore(
        hybrid=[VectorHit(1, 0.9), VectorHit(2, 0.8), VectorHit(3, 0.7)]
    )
    with caplog.at_level("WARNING"):
        hits = await retrieve(
            "问题",
            strategy=Strategy.HYBRID_RERANK,
            plan=QueryPlan("问题", []),
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
            reranker=FakeReranker(error=RuntimeError("CUDA OOM")),
        )

    assert [hit.chunk_id for hit in hits] == [1, 2, 3]
    assert all(hit.rerank_score is None for hit in hits)
    assert "重排失败" in caplog.text


@pytest.mark.asyncio
async def test_rerank_score_count_mismatch_falls_back(
    caplog, sqlite_session_factory
):
    async with sqlite_session_factory() as session:
        for chunk_id in (1, 2, 3):
            await _seed(session, chunk_id)

    store = FakeStore(
        hybrid=[VectorHit(1, 0.9), VectorHit(2, 0.8), VectorHit(3, 0.7)]
    )
    with caplog.at_level("WARNING"):
        hits = await retrieve(
            "问题",
            strategy=Strategy.HYBRID_RERANK,
            plan=QueryPlan("问题", []),
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
            reranker=FakeReranker(scores=[0.9, 0.1]),
        )

    assert [hit.chunk_id for hit in hits] == [1, 2, 3]
    assert all(hit.rerank_score is None for hit in hits)
    assert "不一致" in caplog.text


@pytest.mark.asyncio
async def test_reranker_config_error_propagates(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = FakeStore(hybrid=[VectorHit(1, 0.9)])
    with pytest.raises(RagConfigError):
        await retrieve(
            "问题",
            strategy=Strategy.HYBRID_RERANK,
            plan=QueryPlan("问题", []),
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
            reranker=FakeReranker(error=RagConfigError("没装模型")),
        )


@pytest.mark.asyncio
async def test_category_is_escaped_for_expr(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = FakeStore(dense=[VectorHit(1, 0.9)])
    await retrieve(
        "问题",
        strategy=Strategy.DENSE,
        category='a"b\\c',
        plan=QueryPlan("问题", []),
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    assert store.dense_calls[0]["expr"] == 'category == "a\\"b\\\\c"'


@pytest.mark.asyncio
async def test_control_char_category_becomes_none(
    caplog, sqlite_session_factory
):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = FakeStore(dense=[VectorHit(1, 0.9)])
    with caplog.at_level("WARNING"):
        await retrieve(
            "问题",
            strategy=Strategy.DENSE,
            category="配送\n运费",
            plan=QueryPlan("问题", []),
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
        )

    assert store.dense_calls[0]["expr"] is None
    assert "控制字符" in caplog.text


@pytest.mark.asyncio
async def test_backfill_partial_missing_warns_and_skips(
    caplog, sqlite_session_factory
):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    store = FakeStore(dense=[VectorHit(1, 0.9), VectorHit(99, 0.8)])
    with caplog.at_level("WARNING"):
        hits = await retrieve(
            "问题",
            strategy=Strategy.DENSE,
            plan=QueryPlan("问题", []),
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
        )

    assert [hit.chunk_id for hit in hits] == [1]
    assert "99" in caplog.text


@pytest.mark.asyncio
async def test_backfill_dedupes_duplicate_ids_keeps_max_score(
    sqlite_session_factory,
):
    async with sqlite_session_factory() as session:
        await _seed(session, 1, questions="问1", answer="答1")
        await _seed(session, 2, questions="问2", answer="答2")

    store = FakeStore(
        dense=[
            VectorHit(1, 0.4),
            VectorHit(2, 0.8),
            VectorHit(1, 0.9),
        ]
    )
    hits = await retrieve(
        "问题",
        strategy=Strategy.DENSE,
        plan=QueryPlan("问题", []),
        embedder=FakeEmbedder(),
        store=store,
        session_factory=sqlite_session_factory,
    )

    # 同一 chunk 被 Milvus 返回多次时只留最高分，顺序按分数降序。
    assert [hit.chunk_id for hit in hits] == [1, 2]
    assert hits[0].score == 0.9


@pytest.mark.asyncio
async def test_backfill_all_missing_raises_inconsistent(sqlite_session_factory):
    store = FakeStore(dense=[VectorHit(99, 0.9)])
    with pytest.raises(RagInconsistentError):
        await retrieve(
            "问题",
            strategy=Strategy.DENSE,
            plan=QueryPlan("问题", []),
            embedder=FakeEmbedder(),
            store=store,
            session_factory=sqlite_session_factory,
        )


@pytest.mark.asyncio
async def test_plan_is_used_without_rewriting(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed(session, 1)

    embedder = FakeEmbedder()
    hits = await retrieve(
        "原话",
        strategy=Strategy.DENSE,
        plan=QueryPlan("标准问法", []),
        embedder=embedder,
        store=FakeStore(dense=[VectorHit(1, 0.9)]),
        session_factory=sqlite_session_factory,
        model=ExplodingModel(),
    )

    assert embedder.calls == ["标准问法"]
    assert [hit.chunk_id for hit in hits] == [1]


def test_retrieved_chunk_is_frozen():
    chunk = RetrievedChunk(1, 0.9, None, "c", "q", "a", None, None, False)
    with pytest.raises(Exception):
        chunk.score = 0.1
