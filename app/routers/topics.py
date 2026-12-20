"""ch10 主题分布读接口：`GET /api/topics/distribution`（/admin/topics 用）。"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.repositories.topic_classifications import distribution
from app.topics.taxonomy import LABELS

router = APIRouter()


@router.get("/api/topics/distribution")
async def topic_distribution(
    session: AsyncSession = Depends(get_session),
) -> dict:
    try:
        data = await distribution(session)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    total = data["total_classified"]
    counts = data["counts"]
    items = []
    for label in LABELS:
        count = int(counts.get(label, 0))
        items.append(
            {
                "label": label,
                "count": count,
                "ratio": round(count / total, 4) if total else 0.0,
            }
        )
    return {
        "total_classified": total,
        "unclassified": data["unclassified"],
        "items": items,
    }
