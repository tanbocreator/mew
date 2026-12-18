"""`GET /api/eval/runs`：评估趋势读接口（按时间升序旧→新）。"""

from fastapi import APIRouter, Depends, HTTPException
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
    rows = await list_eval_runs(session, limit=limit)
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
