"""用户主动动作：建工单。

「转人工」是纯前端模拟，没有后端端点；「建工单」才真正写 `tickets` 表。
动作不是一轮对话：这里不写 `messages`，否则下一轮模型会把它当成自己说过
的话，也会和检查点状态分叉。

`max_retries=0` 是刻意的：`create_ticket` 不是幂等的，超时重试会重复建单。
"""

import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.memory import SessionStore, get_session_store
from app.repositories.conversations import create_conversation
from app.schemas import Message
from app.tools.runner import (
    current_conversation_id,
    run_tool,
    set_current_conversation,
)
from app.tools.ticket import TicketType, create_ticket

router = APIRouter()


class TicketActionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    description: Message
    ticket_type: TicketType = "售后"


@router.post("/api/actions/ticket")
async def create_ticket_action(
    req: TicketActionRequest,
    session: AsyncSession = Depends(get_session),
    store: SessionStore = Depends(get_session_store),
) -> dict:
    """按用户点击建单；会话映射不存在时新建一条，保证按钮过期仍可用。"""
    try:
        conversation_id = store.get(req.session_id)
        if conversation_id is None:
            conversation_id = await create_conversation(
                session, user_id=req.user_id
            )
            store.set(req.session_id, conversation_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc

    tool_call = {
        "name": "create_ticket",
        "args": {
            "description": req.description,
            "ticket_type": req.ticket_type,
        },
        "id": f"action_{uuid.uuid4().hex[:12]}",
        "type": "tool_call",
    }

    token = set_current_conversation(conversation_id)
    try:
        outcome = await run_tool(create_ticket, tool_call, max_retries=0)
    finally:
        current_conversation_id.reset(token)

    if not outcome.ok:
        raise HTTPException(status_code=502, detail=outcome.content)
    return {"message": outcome.content}
