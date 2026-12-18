"""低置信度问题入池：拒答路径上的薄封装。

写池是**尽力而为**：DB 慢或挂掉只 warning，返回 `False`，绝不因此
改变拒答结果——用户该看到「证据不足」，而不是一个工具故障。

这里不反向依赖工具层：`conversation_id` 由调用方显式传入，
维持 `rag/ → tools/` 的单向依赖。
"""

import asyncio
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.db import async_session_factory
from app.repositories.low_confidence import insert_low_confidence

logger = logging.getLogger(__name__)

ALLOWED_SOURCES = frozenset({"retrieval_low_conf", "self_check", "user_feedback"})


async def record_low_confidence(
    *,
    raw_question: str,
    source: str,
    reason: str | None,
    conversation_id: int | None,
    retrieved_chunks: list[dict] | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    """写一条低置信度问题；成功 `True`，任何失败 `False` + warning。

    `source` 非法是编程错误，直接 `ValueError`——它不该被当成
    「写池失败」吞掉。`retrieved_chunks` 是落池时 Top 召回片段快照
    （None = 没走检索；[] = 检索过但零命中）。
    """
    if source not in ALLOWED_SOURCES:
        raise ValueError(f"未知的低置信度来源：{source!r}")

    factory = session_factory or async_session_factory

    async def _write() -> None:
        async with factory() as session:
            await insert_low_confidence(
                session,
                conversation_id=conversation_id,
                raw_question=raw_question,
                source=source,
                reason=reason,
                retrieved_chunks=retrieved_chunks,
            )

    try:
        await asyncio.wait_for(
            _write(), timeout=settings.rag_pool_timeout_seconds
        )
        return True
    except Exception as exc:  # noqa: BLE001 - 写池失败不改变拒答结果
        logger.warning("低置信度问题入池失败：%s", exc)
        return False
