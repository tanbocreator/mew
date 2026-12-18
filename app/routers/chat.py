"""`POST /api/chat`：依赖阶段定会话/上下文/种子，流式阶段交给图。

依赖阶段仍然在**响应体开始发送之前**完成所有可能返回真 400/503 的事：
会话解析、写队列屏障、历史读取、预算检查、检查点状态读取、本轮 user
落库。生成器一旦开始 yield，HTTP 状态码就改不了了。

ch07 起模型视图的历史不从 State 拼：锚点是 MySQL `messages.id`，历史行
直接从 `messages` 读；State 只负责完整历史/检查点与当前轮。
"""

import logging
import uuid
from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.sse import EventSourceResponse
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.runtime import get_agent_graph
from app.agent.streaming import (
    TurnInput,
    new_turn_id,
    stream_resume,
    stream_turn,
)
from app.config import settings
from app.context.budget import ContextBudgetError, compute_budget
from app.context.layers import plan_layers, render_history_window
from app.context.observability import log_history_ctx
from app.context.summary import SummaryTaskManager
from app.context.tokens import estimate_text_tokens
from app.db import get_session
from app.memory import SessionStore, get_session_store, rows_to_langchain
from app.repositories.conversations import (
    create_conversation,
    get_for_user,
    touch,
    update_layer1_from,
)
from app.repositories.messages import (
    MessageRow,
    append_many,
    list_for_conversation,
    list_recent_after,
)
from app.schemas import ChatRequest, ResumeRequest
from app.tools import audit
from app.tools.catalog import catalog
from app.write_queue import WriteQueue

logger = logging.getLogger(__name__)

router = APIRouter()


def get_write_queue(request: Request) -> WriteQueue:
    """写队列的依赖。实例由 lifespan 建好挂在 `app.state` 上。"""
    return request.app.state.write_queue


def get_summary_manager(request: Request) -> SummaryTaskManager:
    """摘要调度器的依赖。实例由 lifespan 建好挂在 `app.state` 上。"""
    return request.app.state.summary_manager


async def _turn_dep(
    req: ChatRequest,
    session: AsyncSession = Depends(get_session),
    store: SessionStore = Depends(get_session_store),
    graph: CompiledStateGraph = Depends(get_agent_graph),
    write_queue: WriteQueue = Depends(get_write_queue),
    summary_manager: SummaryTaskManager = Depends(get_summary_manager),
) -> TurnInput:
    """定会话 → 屏障 → 读历史/预算 → 读检查点/种子 → 写 user。

    **顺序不能挪**：

    - 先读历史/检查点再写 user：否则刚写的 user 会被读回来，上下文里
      出现两遍；
    - 先 `aget_state` 再写 user：检查点故障要返 503，且不能留下一条没打到
      图里的孤儿 user。
    """
    turn_id = new_turn_id()
    try:
        if req.conversation_id is not None:
            conv = await get_for_user(
                session, req.conversation_id, req.user_id
            )
            if conv is None:
                raise HTTPException(status_code=404, detail="会话不存在")
            conversation_id = conv.id
            store.set(req.session_id, conversation_id)
        else:
            conversation_id = store.get(req.session_id)
            if conversation_id is None:
                conversation_id = await create_conversation(
                    session, user_id=req.user_id
                )
                store.set(req.session_id, conversation_id)
            conv = await get_for_user(
                session, conversation_id, req.user_id
            )
            if conv is None:
                raise HTTPException(status_code=404, detail="会话不存在")

        # 上一轮的最终 assistant 经写队列异步落库；不屏障会读到缺一条的历史。
        if not await write_queue.wait_writes(
            settings.write_barrier_timeout_seconds
        ):
            logger.warning(
                "写队列屏障未完成：conversation=%s", conversation_id
            )
            # 继续写本轮 user 会让上一轮的行拿到更大的 id，历史按 id 分组
            # 会把旧答案错配到新问题；宁可让客户端稍后重试。
            raise HTTPException(
                status_code=503, detail="消息写入繁忙，请稍后重试"
            )

        # 结束屏障前的读事务：MySQL REPEATABLE READ 下，不 commit 就看不到
        # 屏障期间摘要任务提交的投影/锚点。
        await session.commit()

        # 屏障后重读：摘要任务可能刚推进了锚点/投影。
        conv = await get_for_user(session, conversation_id, req.user_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        summary_text = conv.summary or ""

        # ch08：每轮现问现拿 MCP 工具清单；失败保 last-known-good，不阻断对话。
        try:
            await catalog.refresh()
        except Exception as exc:  # noqa: BLE001 - 发现失败不阻断对话
            logger.warning(
                "catalog_refresh_failed conversation=%s error=%s",
                conversation_id,
                exc,
            )

        rows = await list_recent_after(
            session,
            conversation_id,
            after_id=conv.summary_upto_msg_id,
            limit=settings.conversation_history_limit,
        )
        history_messages = rows_to_langchain(rows)
        history_text, history_count = render_history_window(
            history_messages,
            limit=settings.coreference_history_messages,
        )
        history_ctx = {
            "summary": summary_text,
            "text": history_text,
            "count": history_count,
            "tokens": estimate_text_tokens(
                summary_text + "\n" + history_text
            ),
        }
        # 闲聊/投诉/兜底轮也要有：日志发生在路由之前。
        log_history_ctx(
            conversation_id=conversation_id,
            turn_id=turn_id,
            history_ctx=history_ctx,
        )

        budget = compute_budget(summary_text=summary_text)
        input_tokens = estimate_text_tokens(req.message)
        if input_tokens > settings.max_user_input_tokens:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"输入过长：当前约 {input_tokens} tokens，"
                    f"上限 {settings.max_user_input_tokens}。请缩短后重试。"
                ),
            )

        plan = plan_layers(
            history_messages,
            summary_upto_msg_id=conv.summary_upto_msg_id,
            layer1_from_msg_id=conv.layer1_from_msg_id,
            layer1_budget=budget.layer1_budget,
            layer2_budget=budget.layer2_budget,
            min_raw_turns=settings.context_min_raw_turns,
            assistant_prefix_chars=settings.context_assistant_prefix_chars,
        )
        if plan.demoted and plan.layer1_from_msg_id is not None:
            await update_layer1_from(
                session, conversation_id, plan.layer1_from_msg_id
            )
            logger.info(
                "layer1_demote conversation=%s 层1 降级 %d→%d "
                "turns_moved=%d layer1_from=%s",
                conversation_id,
                plan.layer1_tokens_before,
                plan.layer1_tokens,
                plan.turns_moved,
                plan.layer1_from_msg_id,
            )
        if plan.overflow:
            logger.warning(
                "layer1_overflow conversation=%s 最后一组仍超预算",
                conversation_id,
            )
        if (
            plan.trigger_summary
            and plan.summary_from_msg_id is not None
            and plan.summary_upto_target is not None
        ):
            summary_manager.trigger(
                conversation_id=conversation_id,
                messages=plan.layer2_raw_messages,
                from_msg_id=plan.summary_from_msg_id,
                upto_msg_id=plan.summary_upto_target,
                layer2_tokens=plan.layer2_tokens,
                layer2_budget=budget.layer2_budget,
            )

        config = {"configurable": {"thread_id": str(conversation_id)}}
        try:
            snapshot = await graph.aget_state(config)
        except Exception as exc:  # noqa: BLE001 - 检查点不可用是 503
            logger.exception("读取检查点失败：conversation=%s", conversation_id)
            raise HTTPException(
                status_code=503, detail="会话状态暂时不可用，请稍后重试"
            ) from exc

        # 上一轮停在工单预览、用户没点确认就发了新消息 = 放弃确认；
        # 给那次 create_ticket 补一条「权限拒绝」审计，新轮照常开始。
        if snapshot and getattr(snapshot, "interrupts", ()):
            pending = (snapshot.values or {}).get("pending_write") or {}
            await _audit_abandoned_pending(pending, conversation_id)

        has_messages = bool(
            snapshot.values.get("messages")
            if snapshot and snapshot.values
            else False
        )
        # 检查点为空才灌 MySQL 历史；写 user 之前读，避免把本轮 user 读两遍。
        seed_history: list[BaseMessage] = []
        if not has_messages:
            seed_rows = await list_for_conversation(
                session,
                conversation_id,
                settings.conversation_history_limit,
            )
            seed_history = rows_to_langchain(seed_rows)

        ids = await append_many(
            session,
            [MessageRow(conversation_id, "user", req.message, None, None)],
        )
        current_user_msg_id = ids[0] if ids else None
        await touch(session, conversation_id)

        seed = (
            [*seed_history, HumanMessage(req.message)]
            if not has_messages
            else [HumanMessage(req.message)]
        )
    except HTTPException:
        raise
    except ContextBudgetError as exc:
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
        turn_id=turn_id,
        seed_messages=seed,
        selected_order_id=req.selected_order_id,
        history_ctx=history_ctx,
        summary_upto_msg_id=conv.summary_upto_msg_id,
        layer1_from_msg_id=plan.layer1_from_msg_id,
        history_budget=budget.history_budget,
        layer1_budget=budget.layer1_budget,
        layer2_budget=budget.layer2_budget,
        current_user_msg_id=current_user_msg_id,
        tool_snapshot=catalog.snapshot(),
    )


async def _audit_abandoned_pending(pending: dict, conversation_id: int) -> None:
    """给被放弃确认的写调用补「权限拒绝」审计（best-effort）。"""
    for call in pending.get("calls") or []:
        spec = catalog.get(call.get("name") or "")
        if spec is None or spec.permission != "write":
            continue
        await audit.record_tool_audit(
            conversation_id=conversation_id,
            tool_call_id=call.get("id"),
            tool_name=call.get("name") or "",
            source=spec.source,
            arguments=call.get("args") or {},
            result_summary=None,
            status=audit.STATUS_PERMISSION,
            error="未确认即发起新消息，视为放弃确认",
            retries=0,
            elapsed_ms=0,
        )


@dataclass(frozen=True)
class ResumeTurn:
    conversation_id: int
    session_id: str
    decision: str
    user_id: str = ""
    turn_id: str = ""


async def _resume_dep(
    req: ResumeRequest,
    session: AsyncSession = Depends(get_session),
    store: SessionStore = Depends(get_session_store),
    graph: CompiledStateGraph = Depends(get_agent_graph),
    write_queue: WriteQueue = Depends(get_write_queue),
) -> ResumeTurn:
    """resume 依赖阶段：归属校验 → 屏障 → 有待确认中断才放行。"""
    try:
        if req.conversation_id is not None:
            conv = await get_for_user(
                session, req.conversation_id, req.user_id
            )
            if conv is None:
                raise HTTPException(status_code=404, detail="会话不存在")
            conversation_id = conv.id
            store.set(req.session_id, conversation_id)
        else:
            conversation_id = store.get(req.session_id)
            if conversation_id is None:
                raise HTTPException(status_code=404, detail="会话不存在")
            conv = await get_for_user(session, conversation_id, req.user_id)
            if conv is None:
                raise HTTPException(status_code=404, detail="会话不存在")

        if not await write_queue.wait_writes(
            settings.write_barrier_timeout_seconds
        ):
            raise HTTPException(
                status_code=503, detail="消息写入繁忙，请稍后重试"
            )
        await session.commit()

        config = {"configurable": {"thread_id": str(conversation_id)}}
        try:
            snapshot = await graph.aget_state(config)
        except Exception as exc:  # noqa: BLE001 - 检查点不可用是 503
            logger.exception(
                "读取检查点失败：conversation=%s", conversation_id
            )
            raise HTTPException(
                status_code=503, detail="会话状态暂时不可用，请稍后重试"
            ) from exc
        if not snapshot or not getattr(snapshot, "interrupts", ()):
            raise HTTPException(status_code=400, detail="没有待确认的操作")
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc

    values = snapshot.values or {} if snapshot else {}
    original_turn_id = values.get("turn_id")
    turn_id = original_turn_id or f"resume-{uuid.uuid4().hex}"
    return ResumeTurn(
        conversation_id=conversation_id,
        session_id=req.session_id,
        decision=req.decision,
        user_id=req.user_id,
        turn_id=turn_id,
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


@router.post("/api/chat/resume", response_class=EventSourceResponse)
async def resume(
    req: ResumeRequest,
    turn: ResumeTurn = Depends(_resume_dep),
    graph: CompiledStateGraph = Depends(get_agent_graph),
    queue: WriteQueue = Depends(get_write_queue),
):
    """用户点「确认提交 / 取消」：`Command(resume=...)` 放行被中断的图。"""
    async for event in stream_resume(
        graph,
        turn.conversation_id,
        turn.session_id,
        turn.decision,
        queue,
        user_id=turn.user_id,
        turn_id=turn.turn_id,
    ):
        yield event
