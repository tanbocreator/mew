"""用户主动动作：建工单。

「转人工」是纯前端模拟，没有后端端点；「建工单」才真正写 `tickets` 表。
动作不是一轮对话：这里不写 `messages`，否则下一轮模型会把它当成自己说过
的话，也会和检查点状态分叉。

`max_retries=0` 是刻意的：`create_ticket` 不是幂等的，超时重试会重复建单。
"""

import logging
import re
import uuid

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.runtime import get_agent_graph
from app.config import settings
from app.db import get_session
from app.memory import SessionStore, get_session_store
from app.prompts.refund import REFUND_REASONS
from app.repositories.conversations import create_conversation
from app.repositories.tickets import (
    find_refund_ticket,
    refund_ticket_description,
)
from app.schemas import Message
from app.tools.order import list_orders_for_user
from app.tools.runner import (
    current_conversation_id,
    run_tool,
    set_current_conversation,
)
from app.tools.ticket import TicketType, create_ticket

logger = logging.getLogger(__name__)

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


class RefundActionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    order_id: str = Field(min_length=1, max_length=64)
    reason: str


async def _order_is_allowed(
    graph: CompiledStateGraph,
    conversation_id: int,
    *,
    order_id: str,
    user_id: str,
) -> bool:
    """订单必须属于该用户，或正是当前会话退款子流程取到的那一单。

    前者覆盖订单卡片（`list_orders_for_user` 与选择器同源）；后者覆盖用户
    手输的订单号（如 1001）——它不在 mock 用户列表里，但检查点的
    `refund_order` 证明这一单确实被当前会话取过。
    """
    allowed = {
        item["order_id"]
        for item in list_orders_for_user(
            user_id, limit=settings.order_picker_limit
        )
    }
    if order_id in allowed:
        return True

    try:
        snapshot = await graph.aget_state(
            {"configurable": {"thread_id": str(conversation_id)}}
        )
    except Exception as exc:  # noqa: BLE001 - 检查点故障是 503，不是授权失败
        logger.exception("读取退款会话检查点失败：%s", exc)
        raise HTTPException(
            status_code=503, detail="会话状态暂时不可用，请稍后重试"
        ) from exc

    values = (snapshot.values if snapshot else {}) or {}
    state_order = (values.get("refund_order") or {}).get("order_id")
    if order_id == state_order:
        return True

    # 过期表单：用户问完「订单 1001 能退吗」后又问了别的，正常轮把
    # refund_order 清了，但页面上那张表单还在。只要该订单号出现在本会话
    # **用户自己**的消息里，就仍允许提交；不认 assistant 的转述，避免幻觉单号。
    pattern = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(order_id)}(?![A-Za-z0-9])"
    )
    for message in values.get("messages", []) or []:
        if isinstance(message, HumanMessage) and pattern.search(
            message.text or ""
        ):
            return True
    return False


@router.post("/api/actions/refund")
async def refund_action(
    req: RefundActionRequest,
    session: AsyncSession = Depends(get_session),
    store: SessionStore = Depends(get_session_store),
    graph: CompiledStateGraph = Depends(get_agent_graph),
) -> dict:
    """提交退款申请：写一张 `ticket_type=售后` 的工单，不写 messages。

    复用 `create_ticket`：它会建单并把会话置「已转人工」（工单队列的筛选
    条件）。这是用户点击动作，不是一轮对话；`max_retries=0` 因为建单非幂等。
    服务端幂等靠「同会话 + 同订单 + 同原因」查已有退款单；订单归属靠
    `_order_is_allowed`（用户订单列表或当前会话检查点的 refund_order）。
    """
    if req.reason not in REFUND_REASONS:
        raise HTTPException(status_code=400, detail="退款原因不在固定类目里")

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

    if not await _order_is_allowed(
        graph,
        conversation_id,
        order_id=req.order_id,
        user_id=req.user_id,
    ):
        raise HTTPException(
            status_code=400, detail="订单不属于当前用户或会话"
        )

    try:
        existing = await find_refund_ticket(
            session,
            conversation_id=conversation_id,
            order_id=req.order_id,
            reason=req.reason,
        )
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc
    if existing is not None:
        return {
            "message": "退款申请已提交：" + (
                f"工单已创建：编号 {existing.ticket_no}，"
                f"类型「{existing.ticket_type}」，状态「{existing.status}」。"
            )
        }

    tool_call = {
        "name": "create_ticket",
        "args": {
            "description": refund_ticket_description(
                req.order_id, req.reason
            ),
            "ticket_type": "售后",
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
    return {"message": "退款申请已提交：" + outcome.content}
