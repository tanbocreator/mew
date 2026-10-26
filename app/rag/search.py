"""在线语义检索：向量召回 → 相似度阈值 → 同 id 去重 → MySQL 取正文。

Milvus 只回答「哪些 chunk id 像」，正文、分类、章节路径全部回 MySQL 取。
因此检索结果的可信度取决于两边是否一致：部分缺失（构建中断留下的旧向量）
跳过并 warning，全缺失则说明索引与权威源已经分叉，必须报错让运维看见，
不能静默返回空列表——那会把「知识库坏了」伪装成「没查到」。
"""

import logging
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.db import async_session_factory
from app.rag.embedding import EmbeddingClient, get_embedder
from app.rag.vector_store import VectorStore, get_vector_store
from app.repositories.knowledge import get_chunks_by_ids

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KnowledgeHit:
    """一条检索命中：分数来自 Milvus，其余字段来自 MySQL。"""

    chunk_id: int
    score: float
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool


class RagInconsistentError(Exception):
    """Milvus 有命中，但 MySQL 一个都找不到——索引与权威源失配。"""


async def search_faq(
    question: str,
    *,
    limit: int | None = None,
    embedder: EmbeddingClient | None = None,
    store: VectorStore | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> list[KnowledgeHit]:
    """按语义相似度召回知识块，按分数降序返回。

    空问题直接返回空，不构造客户端、不打开数据库——`query_faq` 工具
    自己会在拿到空结果后给出「没查到」的话术。
    """
    q = question.strip()
    if not q:
        return []

    embedder = embedder or get_embedder()
    store = store or get_vector_store()
    factory = session_factory or async_session_factory
    top_k = settings.rag_top_k if limit is None else limit

    vector = await embedder.embed_query(q)
    raw_hits = await store.search(vector, limit=top_k)

    threshold = settings.rag_score_threshold
    filtered = [hit for hit in raw_hits if hit.score >= threshold]
    if not filtered:
        return []

    # 同一 chunk 可能被召回两次（不同查询路径/重复写入），只留最高分。
    best: dict[int, float] = {}
    for hit in filtered:
        if hit.id not in best or hit.score > best[hit.id]:
            best[hit.id] = hit.score
    ordered_ids = sorted(best, key=lambda chunk_id: (-best[chunk_id], chunk_id))

    async with factory() as session:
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
        KnowledgeHit(
            chunk_id=chunk_id,
            score=best[chunk_id],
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
