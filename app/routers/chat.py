"""`POST /api/chat`：依赖阶段定会话/种子，流式阶段交给图。

依赖阶段仍然在**响应体开始发送之前**完成所有可能返回真 400/503 的事：
会话解析、历史读取、预算检查、检查点状态读取、本轮 user 落库。生成器
一旦开始 yield，HTTP 状态码就改不了了。

生成器本身只剩一行转发：`stream_turn` 负责把图事件翻译成 SSE，路由不再
认识工具、不再写编排分支。
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.sse import EventSourceResponse
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.runtime import get_agent_graph
from app.agent.streaming import TurnInput, new_turn_id, stream_turn
from app.config import settings
from app.db import get_session
from app.memory import (
    ContextOverflowError,
    SessionStore,
    build_context,
    get_session_store,
    rows_to_langchain,
)
from app.prompts.customer_service import (
    DEFAULT_BRAND_NAME,
    DEFAULT_BUSINESS_SCOPE,
    render_system_message,
)
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many, recent
from app.schemas import ChatRequest
from app.write_queue import WriteQueue

logger = logging.getLogger(__name__)

router = APIRouter()


def get_write_queue(request: Request) -> WriteQueue:
    """写队列的依赖。实例由 lifespan 建好挂在 `app.state` 上。"""
    return request.app.state.write_queue


async def _turn_dep(
    req: ChatRequest,
    session: AsyncSession = Depends(get_session),
    store: SessionStore = Depends(get_session_store),
    graph: CompiledStateGraph = Depends(get_agent_graph),
) -> TurnInput:
    """定会话 → 读历史/裁剪 → 读检查点 → 写 user → 决定种子。

    **顺序不能挪**：

    - 先 `build_context` 再写 user：否则刚写的 user 会被 `recent` 读回来，
      上下文里出现两遍；
    - 先 `aget_state` 再写 user：检查点故障要返 503，且不能留下一条没打到
      图里的孤儿 user。
    """
    system_prompt = render_system_message(
        brand_name=DEFAULT_BRAND_NAME, business_scope=DEFAULT_BUSINESS_SCOPE
    )
    try:
        conversation_id = store.get(req.session_id)
        if conversation_id is None:
            conversation_id = await create_conversation(
                session, user_id=req.user_id
            )
            store.set(req.session_id, conversation_id)

        rows = await recent(
            session, conversation_id, settings.history_read_limit
        )
        context = build_context(
            rows_to_langchain(rows),
            req.message,
            system_prompt=system_prompt.content,
            budget=settings.context_token_budget,
            min_keep_turns=settings.min_keep_turns,
        )

        config = {"configurable": {"thread_id": str(conversation_id)}}
        try:
            snapshot = await graph.aget_state(config)
        except Exception as exc:  # noqa: BLE001 - 检查点不可用是 503
            logger.exception("读取检查点失败：conversation=%s", conversation_id)
            raise HTTPException(
                status_code=503, detail="会话状态暂时不可用，请稍后重试"
            ) from exc

        has_messages = bool(
            snapshot.values.get("messages")
            if snapshot and snapshot.values
            else False
        )
        # 检查点为空才灌 MySQL 历史；已有状态只传本轮 user，避免历史翻倍。
        seed = (
            [HumanMessage(req.message)]
            if has_messages
            else context[1:]
        )

        await append_many(
            session,
            [MessageRow(conversation_id, "user", req.message, None, None)],
        )
    except ContextOverflowError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc

    return TurnInput(
        conversation_id=conversation_id,
        session_id=req.session_id,
        user_id=req.user_id,
        user_message=req.message,
        turn_id=new_turn_id(),
        seed_messages=seed,
        selected_order_id=req.selected_order_id,
    )


@router.post("/api/chat", response_class=EventSourceResponse)
async def chat(
    req: ChatRequest,
    turn: TurnInput = Depends(_turn_dep),
    graph: CompiledStateGraph = Depends(get_agent_graph),
    queue: WriteQueue = Depends(get_write_queue),
):
    """逐事件推送；正常结束推 `done`，流内故障推 `error`。

    必须是 **async 生成器 + `response_class=`**，不能 `return
    EventSourceResponse(gen())`（ch01 坑 1）。
    """
    async for event in stream_turn(graph, turn, queue):
        yield event
