"""`POST /api/feedback`：👎 未解决反馈落低置信度池（ch09）。

用户点 👎 时把该轮用户问题写进 `low_confidence_questions`
（source=user_feedback），并尽力从 LangGraph 检查点回捞当轮召回快照
`retrieval_snapshot`：只有检查点里的 `turn_id` 与请求一致才采用，
对不上（旧消息被后续轮覆盖）或该轮没走检索就留 NULL。
检查点读失败只是降级为快照 NULL，不阻止落池。
"""

import logging

from fastapi import APIRouter, Depends, HTTPException
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.runtime import get_agent_graph
from app.db import get_session
from app.repositories.conversations import get_for_user
from app.repositories.low_confidence import insert_low_confidence
from app.schemas import FeedbackRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/api/feedback")
async def create_feedback(
    req: FeedbackRequest,
    session: AsyncSession = Depends(get_session),
    graph: CompiledStateGraph = Depends(get_agent_graph),
) -> dict:
    try:
        conv = await get_for_user(session, req.conversation_id, req.user_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    if conv is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    if req.rating == "up":
        return {"recorded": False}

    state = None
    try:
        state = await graph.aget_state(
            {"configurable": {"thread_id": str(req.conversation_id)}}
        )
    except Exception as exc:  # noqa: BLE001 - 检查点读失败只降级为快照 NULL
        logger.warning(
            "👎 回捞检查点失败 conversation=%s error=%s",
            req.conversation_id,
            exc,
        )

    values = getattr(state, "values", None) or {}
    state_match = values.get("turn_id") == req.turn_id
    raw_question = (
        str(values.get("user_message") or "").strip() if state_match else ""
    )
    if not raw_question:
        raw_question = req.question.strip()
    if not raw_question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    snapshot = None
    if state_match:
        candidate = values.get("retrieval_snapshot")
        if isinstance(candidate, list):
            snapshot = candidate

    try:
        pool_id = await insert_low_confidence(
            session,
            conversation_id=req.conversation_id,
            raw_question=raw_question,
            source="user_feedback",
            reason="用户反馈未解决（👎）",
            retrieved_chunks=snapshot,
        )
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    return {"recorded": True, "pool_id": pool_id}
