"""编造个案台账仓储（spec §6.2）。

评估脚本每判出一条不被证据支持的断言就调用一次 `upsert_faith_case`：
`eval_id` 不存在则插入，存在则累计次数并更新内容。复发（原状态不是
「未解决」）要退回「未解决」、清空处置说明，但**保留 `resolved_at`**，
用来辨认同一题又编了一次。

评估进程单线程，按 spec 不做并发控制。写函数自带 commit。
"""

from datetime import datetime
from typing import Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import FaithCase


async def upsert_faith_case(
    session: AsyncSession,
    *,
    eval_id: str,
    bucket: str,
    query: str,
    strategy: str,
    answer: str,
    reason: str,
    citations: list[dict] | None,
    judge_model: str | None,
) -> None:
    """按 `eval_id` 插入或更新一条编造个案。"""
    row = await session.scalar(select(FaithCase).where(FaithCase.eval_id == eval_id))
    if row is None:
        session.add(
            FaithCase(
                eval_id=eval_id,
                bucket=bucket,
                query=query,
                strategy=strategy,
                answer=answer,
                reason=reason,
                citations=citations,
                judge_model=judge_model,
            )
        )
        await session.commit()
        return

    row.bucket = bucket
    row.query = query
    row.strategy = strategy
    row.answer = answer
    row.reason = reason
    row.citations = citations
    row.judge_model = judge_model
    row.seen_count += 1
    row.last_seen_at = datetime.now()
    if row.status != "未解决":
        # 复发：状态退回未解决，处置说明清空；resolved_at 保留作标记。
        row.status = "未解决"
        row.resolution = None
    await session.commit()


async def list_faith_cases(
    session: AsyncSession, *, eval_ids: Sequence[str] | None = None
) -> list[FaithCase]:
    """按 id 顺序读台账；传 `eval_ids` 时只读这些题号。"""
    stmt = select(FaithCase).order_by(FaithCase.id)
    if eval_ids is not None:
        if not eval_ids:
            return []
        stmt = stmt.where(FaithCase.eval_id.in_(list(eval_ids)))
    return list((await session.scalars(stmt)).all())


async def count_faith_cases(session: AsyncSession) -> int:
    return int(await session.scalar(select(func.count()).select_from(FaithCase)) or 0)
