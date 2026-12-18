"""四策略检索：dense / BM25 / hybrid(RRF) / hybrid+重排。

Milvus 只回答「哪些 chunk id 像、排第几」，正文与元数据永远从 MySQL
回填。这一层**不做阈值过滤**：评估要看到原始排序，生产门槛在
`app/rag/gate.py` 与 `query_faq` 那一侧。

同义词只拼进 BM25 的查询串，**绝不写入索引**——索引侧多存一份，
dense 召回会被同义文本稀释，而 BM25 只需要查询侧扩词。
"""

import asyncio
import logging
from dataclasses import dataclass, replace
from enum import Enum
from typing import Sequence

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.db import async_session_factory
from app.rag.chunker import vector_text
from app.rag.embedding import EmbeddingClient, get_embedder
from app.rag.query_understanding import QueryPlan, build_query_plan
from app.rag.reranker import Reranker, get_reranker
from app.rag.vector_store import (
    RagConfigError,
    VectorHit,
    VectorStore,
    get_vector_store,
)
from app.repositories.knowledge import get_chunks_by_ids
from app.tracing import trace_span

logger = logging.getLogger(__name__)


class Strategy(str, Enum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@dataclass(frozen=True)
class RetrievedChunk:
    """一条候选证据。`score` 是该策略的排序分，`rerank_score` 仅重排策略有。"""

    chunk_id: int
    score: float
    rerank_score: float | None
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool


class RagInconsistentError(Exception):
    """Milvus 有命中，但 MySQL 一个都找不到——索引与权威源失配。"""


def _category_expr(category: str | None) -> str | None:
    """把品类名翻译成 Milvus 过滤表达式；控制字符直接视为无效。

    表达式里双引号与反斜杠必须转义，否则一个带引号的品类名就能把
    过滤条件改写成另一条表达式（Milvus 表达式没有参数绑定）。
    """
    if category is None:
        return None
    value = category.strip()
    if not value:
        return None
    if any(ord(ch) < 32 for ch in value):
        logger.warning("category 含控制字符，已忽略过滤条件：%r", value)
        return None
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'category == "{escaped}"'


def _bm25_query(plan: QueryPlan) -> str:
    """BM25 查询串 = 标准问法 + 关键词；关键词只在这里出现。"""
    if not plan.keywords:
        return plan.canonical
    return plan.canonical + "\n" + " ".join(plan.keywords)


async def _backfill(
    raw_hits: Sequence[VectorHit],
    session_factory: async_sessionmaker[AsyncSession],
) -> list[RetrievedChunk]:
    """按分数去重排序后，一次 MySQL 查询取回正文。

    部分缺失是构建中断留下的旧向量，跳过并 warning；全部缺失说明
    索引与权威源已经分叉，必须报错，不能伪装成「没查到」。
    """
    best: dict[int, float] = {}
    for hit in raw_hits:
        if hit.id not in best or hit.score > best[hit.id]:
            best[hit.id] = hit.score
    ordered_ids = sorted(best, key=lambda chunk_id: (-best[chunk_id], chunk_id))

    async with session_factory() as session:
        rows = await get_chunks_by_ids(session, ordered_ids)
    row_map = {row.id: row for row in rows}

    missing = [chunk_id for chunk_id in ordered_ids if chunk_id not in row_map]
    if missing:
        if len(missing) == len(ordered_ids):
            raise RagInconsistentError(
                f"Milvus 命中 {ordered_ids}，但 MySQL 全部缺失：{missing}"
            )
        logger.warning("Milvus 命中但 MySQL 缺失，已跳过：%s", missing)

    return [
        RetrievedChunk(
            chunk_id=chunk_id,
            score=best[chunk_id],
            rerank_score=None,
            category=row.category,
            questions=row.questions,
            answer=row.answer,
            section_path=row.section_path,
            content_type=row.content_type,
            is_key_clause=row.is_key_clause,
        )
        for chunk_id in ordered_ids
        if (row := row_map.get(chunk_id)) is not None
    ]


async def _rerank(
    query: str,
    hits: Sequence[RetrievedChunk],
    limit: int,
    reranker: Reranker | None,
) -> list[RetrievedChunk]:
    """重排全部候选再截断。

    配置错误（模型没装/路径不对）必须原样抛：静默退化成 hybrid 会让
    「重排不可用」永远看不见。已加载但单次推理失败/OOM 才 fail-open，
    并留下 warning 标记降级。
    """
    passages = [vector_text(c.category, c.questions, c.answer) for c in hits]

    try:
        # 首次懒加载是同步的 CUDA 读盘，必须挪出事件循环；预热关闭
        # 或预热失败时，这一步会卡 5–15 秒。
        reranker = reranker or await asyncio.to_thread(get_reranker)
        scores = await reranker.score(query, passages)
    except RagConfigError:
        raise
    except Exception as exc:  # noqa: BLE001 - 推理故障降级，配置错误已单独抛出
        logger.warning("重排失败，退回 hybrid 顺序：%s", exc)
        return list(hits[:limit])

    if len(scores) != len(passages):
        logger.warning(
            "重排分数数量 %d 与候选数 %d 不一致，退回 hybrid 顺序",
            len(scores),
            len(passages),
        )
        return list(hits[:limit])

    ranked = [
        replace(chunk, rerank_score=float(score))
        for chunk, score in zip(hits, scores)
    ]
    # 稳定排序：同分时保持 hybrid 的先后，评估结果才可复现。
    ranked.sort(key=lambda chunk: chunk.rerank_score, reverse=True)
    return ranked[:limit]


def _trace_hits(hits: Sequence[RetrievedChunk]) -> list[dict]:
    """trace span 里的检索输出：Top 命中 + 截断正文（防 trace 过大）。"""
    return [
        {
            "chunk_id": hit.chunk_id,
            "section_path": hit.section_path,
            "question": hit.questions,
            "answer": hit.answer[:300],
            "score": hit.score,
            "rerank_score": hit.rerank_score,
        }
        for hit in hits
    ]


async def retrieve(
    question: str,
    *,
    strategy: Strategy,
    top_k: int | None = None,
    category: str | None = None,
    plan: QueryPlan | None = None,
    embedder: EmbeddingClient | None = None,
    store: VectorStore | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    reranker: Reranker | None = None,
    model=None,
) -> list[RetrievedChunk]:
    """按策略召回并回填正文；`plan` 由调用方给出时不再改写。"""
    strategy = Strategy(strategy)
    with trace_span(
        "retrieve",
        input={
            "question": question,
            "strategy": strategy.value,
            "top_k": top_k,
            "category": category,
        },
    ) as span:
        q = question.strip()
        if not q:
            span.update(output=[])
            return []

        plan = plan or await build_query_plan(q, model=model)
        expr = _category_expr(category)
        store = store or get_vector_store()

        if strategy is Strategy.BM25:
            # 纯 BM25 不碰嵌入模型：关键词路径必须能在嵌入服务挂掉时独立工作。
            raw_hits = await store.bm25_search(
                _bm25_query(plan), limit=settings.rag_sparse_top_k, expr=expr
            )
        else:
            embedder = embedder or get_embedder()
            vector = await embedder.embed_query(plan.canonical)
            if strategy is Strategy.DENSE:
                raw_hits = await store.search(
                    vector, limit=settings.rag_dense_top_k, expr=expr
                )
            else:
                raw_hits = await store.hybrid_search(
                    vector,
                    _bm25_query(plan),
                    limit=settings.rag_fusion_top_k,
                    rrf_k=settings.rag_rrf_k,
                    expr=expr,
                )

        if not raw_hits:
            span.update(output=[])
            return []

        hits = await _backfill(
            raw_hits, session_factory or async_session_factory
        )
        limit = settings.rag_rerank_top_n if top_k is None else top_k

        if strategy is Strategy.HYBRID_RERANK:
            result = await _rerank(plan.canonical, hits, limit, reranker)
        else:
            result = hits[:limit]
        span.update(output=_trace_hits(result))
        return result

async def retrieve_multi(
    queries: Sequence[str],
    *,
    plan: QueryPlan,
    top_k: int | None = None,
    category: str | None = None,
    embedder: EmbeddingClient | None = None,
    store: VectorStore | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    reranker: Reranker | None = None,
) -> list[RetrievedChunk]:
    """多条查询各跑一次 hybrid，跨查询 RRF 去重，再**只回填/重排一次**。

    分数不可跨查询直接比较；RRF 只看名次，所以合并用第二层 RRF。canonical
    那条的 BM25 查询串带 `plan.keywords`，扩写查询只用自己的文本。
    """
    cleaned: list[str] = []
    for value in queries:
        text = str(value).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    if not cleaned:
        return []

    if len(cleaned) == 1:
        return await retrieve(
            cleaned[0],
            strategy=Strategy.HYBRID_RERANK,
            top_k=top_k,
            category=category,
            plan=plan,
            embedder=embedder,
            store=store,
            session_factory=session_factory,
            reranker=reranker,
        )

    with trace_span(
        "retrieve",
        input={
            "queries": list(cleaned),
            "strategy": Strategy.HYBRID_RERANK.value,
            "top_k": top_k,
            "category": category,
        },
    ) as span:
        embedder = embedder or get_embedder()
        store = store or get_vector_store()
        expr = _category_expr(category)

        async def _search_once(query: str) -> list[VectorHit]:
            vector = await embedder.embed_query(query)
            bm25_text = _bm25_query(plan) if query == plan.canonical else query
            return await store.hybrid_search(
                vector,
                bm25_text,
                limit=settings.rag_fusion_top_k,
                rrf_k=settings.rag_rrf_k,
                expr=expr,
            )

        results = await asyncio.gather(
            *(_search_once(query) for query in cleaned),
            return_exceptions=True,
        )

        lists: list[tuple[str, Sequence[VectorHit]]] = []
        first_error: BaseException | None = None
        for query, result in zip(cleaned, results):
            if isinstance(result, BaseException):
                logger.warning("多查询检索中「%s」失败，跳过：%s", query, result)
                if first_error is None:
                    first_error = result
                continue
            lists.append((query, result))

        if not lists:
            if first_error is not None:
                raise first_error
            span.update(output=[])
            return []

        scores: dict[int, float] = {}
        for _query, raw_hits in lists:
            for rank, hit in enumerate(raw_hits):
                scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (
                    settings.rag_rrf_k + rank + 1
                )

        if not scores:
            span.update(output=[])
            return []

        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        merged = [VectorHit(chunk_id, score) for chunk_id, score in ordered]
        hits = await _backfill(
            merged, session_factory or async_session_factory
        )
        limit = settings.rag_rerank_top_n if top_k is None else top_k
        result = await _rerank(plan.canonical, hits, limit, reranker)
        span.update(output=_trace_hits(result))
        return result
