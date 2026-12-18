"""ch09 待审队列审核 API：列表、详情、通过（写回知识库）、驳回。

通过的路径：校验 → `add_reviewed_chunk`（ch03 落库流程：MySQL pending →
嵌入 → Milvus upsert → done）→ 审核行置「通过」并写 `approved_answer`。
向量化失败返 502 且审核状态保持「待审」，可安全重试。
"""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.rag.build import add_reviewed_chunk
from app.repositories.review_queue import (
    get_gap,
    list_merged_raw,
    list_queue as list_queue_rows,
    mark_approved,
    mark_rejected,
)
from app.schemas import ReviewApproveRequest

logger = logging.getLogger(__name__)

router = APIRouter()

_VALID_STATUSES = {"待审", "通过", "驳回"}


def _iso(value):
    return value.isoformat() if value is not None else None


def _gap_dict(gap) -> dict:
    return {
        "id": gap.id,
        "normalized_question": gap.normalized_question,
        "ai_suggested_answer": gap.ai_suggested_answer,
        "occurrence_count": gap.occurrence_count,
        "review_status": gap.review_status,
        "approved_answer": gap.approved_answer,
        "created_at": _iso(gap.created_at),
        "updated_at": _iso(gap.updated_at),
    }


@router.get("/api/review/queue")
async def list_queue(
    status: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> dict:
    if status not in (None, "") and status not in _VALID_STATUSES:
        raise HTTPException(status_code=400, detail=f"非法状态：{status}")
    try:
        rows = await list_queue_rows(session, status=status or None)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    return {"items": [_gap_dict(row) for row in rows]}


@router.get("/api/review/queue/{gap_id}")
async def queue_detail(
    gap_id: int,
    session: AsyncSession = Depends(get_session),
) -> dict:
    try:
        gap = await get_gap(session, gap_id)
        if gap is None:
            raise HTTPException(status_code=404, detail="缺口不存在")
        raw_rows = await list_merged_raw(session, gap_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    payload = _gap_dict(gap)
    payload["raw_questions"] = [
        {
            "id": row.id,
            "raw_question": row.raw_question,
            "source": row.source,
            "reason": row.reason,
            "retrieved_chunks": row.retrieved_chunks,
            "created_at": _iso(row.created_at),
        }
        for row in raw_rows
    ]
    return payload


@router.post("/api/review/queue/{gap_id}/approve")
async def approve(
    gap_id: int,
    req: ReviewApproveRequest,
    session: AsyncSession = Depends(get_session),
) -> dict:
    answer = req.approved_answer.strip()
    if not answer:
        raise HTTPException(status_code=400, detail="核准答案不能为空")
    override = None
    if req.normalized_question is not None:
        override = req.normalized_question.strip()
        if not override or len(override) > 512:
            raise HTTPException(
                status_code=400, detail="标准化问题不能为空且不超过 512 字"
            )
    try:
        gap = await get_gap(session, gap_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    if gap is None:
        raise HTTPException(status_code=404, detail="缺口不存在")
    if gap.review_status != "待审":
        raise HTTPException(
            status_code=409, detail=f"当前状态为「{gap.review_status}」，不能通过"
        )

    final_question = override or gap.normalized_question
    try:
        chunk_id, vector_id = await add_reviewed_chunk(
            question=final_question, answer=answer
        )
    except Exception as exc:  # noqa: BLE001 - 向量化/落库失败返回 502
        logger.exception("审核通过写知识库失败 gap=%s", gap_id)
        raise HTTPException(
            status_code=502, detail="写入知识库失败，请稍后重试"
        ) from exc

    try:
        updated = await mark_approved(
            session,
            gap_id,
            approved_answer=answer,
            normalized_question=override,
        )
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    if not updated:
        raise HTTPException(
            status_code=409, detail="缺口状态已变化，不能通过"
        )
    return {
        "id": gap_id,
        "review_status": "通过",
        "chunk_id": chunk_id,
        "vector_id": vector_id,
    }


@router.post("/api/review/queue/{gap_id}/reject")
async def reject(
    gap_id: int,
    session: AsyncSession = Depends(get_session),
) -> dict:
    try:
        gap = await get_gap(session, gap_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    if gap is None:
        raise HTTPException(status_code=404, detail="缺口不存在")
    if gap.review_status != "待审":
        raise HTTPException(
            status_code=409, detail=f"当前状态为「{gap.review_status}」，不能驳回"
        )
    try:
        updated = await mark_rejected(session, gap_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    if not updated:
        raise HTTPException(
            status_code=409, detail="缺口状态已变化，不能驳回"
        )
    return {"id": gap_id, "review_status": "驳回"}
