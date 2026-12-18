"""ch09 评估轮次仓储（`eval_runs`）：一轮一行，趋势按时间正序读回。"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import EvalRun


async def insert_eval_run(
    session: AsyncSession,
    *,
    triggered_by: str,
    dataset_size: int,
    metrics: dict,
) -> int:
    row = EvalRun(
        triggered_by=triggered_by,
        dataset_size=dataset_size,
        metrics=metrics,
    )
    session.add(row)
    await session.commit()
    return row.id


async def list_eval_runs(
    session: AsyncSession, limit: int = 30
) -> list[EvalRun]:
    """取最新 N 条，返回时按 id/时间正序（旧 → 新）便于连趋势。"""
    rows = list(
        await session.scalars(
            select(EvalRun).order_by(EvalRun.id.desc()).limit(limit)
        )
    )
    rows.reverse()
    return rows
