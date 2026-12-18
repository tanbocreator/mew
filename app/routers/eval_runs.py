"""`GET /api/eval/runs`：评估趋势读接口（按时间升序旧→新）。"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.repositories.eval_runs import list_eval_runs

router = APIRouter()


@router.get("/api/eval/runs")
async def list_runs(
    limit: int = 30,
    session: AsyncSession = Depends(get_session),
) -> dict:
    if not (1 <= limit <= 100):
        raise HTTPException(status_code=400, detail="limit 必须在 1..100 之间")
    try:
        rows = await list_eval_runs(session, limit=limit)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    return {
        "runs": [
            {
                "id": row.id,
                "triggered_by": row.triggered_by,
                "dataset_size": row.dataset_size,
                "metrics": row.metrics,
                "created_at": row.created_at.isoformat()
                if row.created_at is not None
                else None,
            }
            for row in rows
        ]
    }
