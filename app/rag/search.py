"""dense-only 兼容包装：ch03 的 `search_faq` 契约保持不变。

生产路径已经换成 `retrieval.retrieve`（四策略 + 重排 + 证据闸）；
这里只给旧调用方与 `eval.run_rag_eval --case resume` 留一个入口。
阈值过滤仍在本层做——`retrieve` 刻意不做阈值，评估要看原始排序。
"""

import logging
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.rag.embedding import EmbeddingClient
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RagInconsistentError, Strategy, retrieve
from app.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

# 旧 import 路径继续可用：`from app.rag.search import RagInconsistentError`。
__all__ = ["KnowledgeHit", "RagInconsistentError", "search_faq"]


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


async def search_faq(
    question: str,
    *,
    limit: int | None = None,
    embedder: EmbeddingClient | None = None,
    store: VectorStore | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> list[KnowledgeHit]:
    """dense-only 检索，按 `RAG_SCORE_THRESHOLD` 过滤后返回。

    空问题直接返回空，不构造客户端、不打开数据库。
    """
    q = question.strip()
    if not q:
        return []

    top_k = settings.rag_top_k if limit is None else limit
    chunks = await retrieve(
        q,
        strategy=Strategy.DENSE,
        top_k=top_k,
        plan=QueryPlan(q, []),
        embedder=embedder,
        store=store,
        session_factory=session_factory,
    )

    threshold = settings.rag_score_threshold
    return [
        KnowledgeHit(
            chunk_id=chunk.chunk_id,
            score=chunk.score,
            category=chunk.category,
            questions=chunk.questions,
            answer=chunk.answer,
            section_path=chunk.section_path,
            content_type=chunk.content_type,
            is_key_clause=chunk.is_key_clause,
        )
        for chunk in chunks
        if chunk.score >= threshold
    ]
