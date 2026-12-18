"""把 LangGraph 的 custom/updates 事件翻译成现有 SSE 契约。

事件映射：

- `custom.token` → `token`；`custom.tool_start/tool_end/citations/actions/stage`
  原样（去掉内部 `type` 字段）；
- `custom.tool_trace` → **不推前端**，把工具轨迹立刻投写队列，并清空
  当前可见缓冲（前言行已随工具轨迹落库）；
- `updates` → 只处理三个固定出口的 `reply/actions`（Agent 的 token/actions
  已经在 custom 里，不能重复推）；
- ch08：`updates` 里的 `__interrupt__` → SSE `ticket_preview`；被中断的流
  **不把缓冲文本投写队列**（前言随检查点进 state，resume 时由 confirm 节点
  连同工具轨迹一起落库），`done` 带 `interrupted`；
- `finally` → 把当前缓冲的最终 assistant 文本投队列；断连也走这里。

`stream_resume` 用 `Command(resume=...)` 驱动同一套翻译。
"""

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field

from fastapi.sse import ServerSentEvent
from langchain_core.messages import BaseMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.prompts.workflow import EMPTY_REPLY_FAIL
from app.repositories.messages import MessageRow
from app.tracing import turn_trace
from app.write_queue import WriteQueue

logger = logging.getLogger(__name__)

_FIXED_REPLY_NODES = {"complaint_reply", "chitchat_reply", "fallback_reply"}
_FORWARD_EVENTS = {
    "token",
    "tool_start",
    "tool_end",
    "citations",
    "actions",
    "order_select",
    "refund_form",
    "stage",
}


@dataclass(frozen=True)
class TurnInput:
    """依赖阶段算好、流式阶段直接用的那一份事实。"""

    conversation_id: int
    session_id: str
    user_id: str
    user_message: str
    turn_id: str
    seed_messages: list[BaseMessage]
    selected_order_id: str | None = None
    # ch07：路由依赖算好的上下文材料；旧构造点靠默认值继续可用。
    history_ctx: dict = field(default_factory=dict)
    summary_upto_msg_id: int | None = None
    layer1_from_msg_id: int | None = None
    history_budget: int = 0
    layer1_budget: int = 0
    layer2_budget: int = 0
    current_user_msg_id: int | None = None
    # ch08：本轮工具清单快照（纯 dict，可进检查点）。
    tool_snapshot: list[dict] = field(default_factory=list)


def _graph_input(turn: TurnInput) -> dict:
    return {
        "messages": turn.seed_messages,
        "session_id": turn.session_id,
        "user_id": turn.user_id,
        "conversation_id": turn.conversation_id,
        "user_message": turn.user_message,
        "turn_id": turn.turn_id,
        # 每轮显式传（没有就是 None），防止上一轮的隐藏回填值残留。
        "selected_order_id": turn.selected_order_id,
        "history_ctx": turn.history_ctx,
        "summary_upto_msg_id": turn.summary_upto_msg_id,
        "layer1_from_msg_id": turn.layer1_from_msg_id,
        "history_budget": turn.history_budget,
        "layer1_budget": turn.layer1_budget,
        "layer2_budget": turn.layer2_budget,
        "current_user_msg_id": turn.current_user_msg_id,
        "tool_snapshot": turn.tool_snapshot,
    }


def _interrupt_payload(data: dict) -> dict | None:
    """从 updates 的 `__interrupt__` 里取可推给前端的 payload。"""
    items = data.get("__interrupt__") or ()
    if not items:
        return None
    first = items[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else {"value": value}


async def _stream_graph(
    graph: CompiledStateGraph,
    graph_input,
    config: dict,
    *,
    conversation_id: int,
    session_id: str,
    turn_id: str,
    queue: WriteQueue,
) -> AsyncIterator[ServerSentEvent]:
    """驱动图并逐事件转发；所有收尾路径共用同一个 finally。"""
    parts: list[str] = []
    finished = False
    interrupted = False

    try:
        async for chunk in graph.astream(
            graph_input,
            config,
            stream_mode=["custom", "updates"],
            version="v2",
        ):
            kind = chunk.get("type")
            data = chunk.get("data")

            if kind == "custom":
                payload = data or {}
                event_type = payload.get("type")

                if event_type == "token":
                    text = payload.get("text") or ""
                    if text:
                        parts.append(text)
                        yield ServerSentEvent(
                            event="token", data={"text": text}
                        )
                    continue

                if event_type == "tool_trace":
                    rows = payload.get("rows") or []
                    if rows:
                        queue.enqueue(rows)
                        # 这一段的前言行已随轨迹落库；最终 assistant 只留
                        # 工具之后新生成的部分。
                        parts.clear()
                    continue

                if event_type in _FORWARD_EVENTS:
                    yield ServerSentEvent(
                        event=event_type,
                        data={
                            key: value
                            for key, value in payload.items()
                            if key != "type"
                        },
                    )
                else:
                    logger.debug("忽略未知 custom 事件：%r", event_type)
                continue

            if kind == "updates":
                if isinstance(data, dict) and "__interrupt__" in data:
                    payload = _interrupt_payload(data) or {}
                    interrupted = True
                    event_type = payload.get("type") or "interrupt"
                    yield ServerSentEvent(
                        event=event_type,
                        data={
                            key: value
                            for key, value in payload.items()
                            if key != "type"
                        },
                    )
                    continue
                for node_name, update in (data or {}).items():
                    if node_name not in _FIXED_REPLY_NODES or not isinstance(
                        update, dict
                    ):
                        continue
                    reply = update.get("reply")
                    if reply:
                        parts.append(reply)
                        yield ServerSentEvent(
                            event="token", data={"text": reply}
                        )
                    actions = update.get("actions")
                    if actions:
                        yield ServerSentEvent(
                            event="actions", data={"items": actions}
                        )

        finished = True
        if not parts and not interrupted:
            # 理论上每个出口都会吐字；万一没有，给用户一句可读的兜底，
            # 而不是一张空白回复卡。
            logger.warning(
                "本轮没有产生任何文本：turn=%s conversation=%s",
                turn_id,
                conversation_id,
            )
            parts.append(EMPTY_REPLY_FAIL)
            yield ServerSentEvent(
                event="token", data={"text": EMPTY_REPLY_FAIL}
            )
    except Exception as exc:  # noqa: BLE001 - 流开始后只能推 error 事件
        logger.exception("对话流失败：turn=%s", turn_id)
        yield ServerSentEvent(event="error", data={"message": str(exc)})
    finally:
        # 断连时这里任何 await 都会被同一个取消作用域再次取消，只能同步
        # enqueue。空文本不投，避免历史里出现一条配不上 user 的空回复。
        # 被中断的流不投：前言已随 AI 消息进检查点，resume 时 confirm 节点
        # 会把这一对 assistant+tool 一起落库，避免前言落两遍。
        text = "".join(parts)
        if text and not interrupted:
            queue.enqueue(
                [
                    MessageRow(
                        conversation_id,
                        "assistant",
                        text,
                        None,
                        None,
                    )
                ]
            )

    if finished:
        yield ServerSentEvent(
            event="done",
            data={
                "session_id": session_id,
                "conversation_id": conversation_id,
                "turn_id": turn_id,
                "interrupted": interrupted,
            },
        )


async def stream_turn(
    graph: CompiledStateGraph,
    turn: TurnInput,
    queue: WriteQueue,
) -> AsyncIterator[ServerSentEvent]:
    config = {"configurable": {"thread_id": str(turn.conversation_id)}}
    # aclosing：客户端断连时把 close 转发进 _stream_graph，让它的 finally
    # 立刻把已生成的部分投写队列（异步 for 不会自动关闭内层生成器）。
    with turn_trace(
        user_id=turn.user_id,
        conversation_id=turn.conversation_id,
        turn_id=turn.turn_id,
        input={"user_message": turn.user_message},
    ):
        async with aclosing(
            _stream_graph(
                graph,
                _graph_input(turn),
                config,
                conversation_id=turn.conversation_id,
                session_id=turn.session_id,
                turn_id=turn.turn_id,
                queue=queue,
            )
        ) as events:
            async for event in events:
                yield event


async def stream_resume(
    graph: CompiledStateGraph,
    conversation_id: int,
    session_id: str,
    decision: str,
    queue: WriteQueue,
    *,
    user_id: str = "",
    turn_id: str | None = None,
) -> AsyncIterator[ServerSentEvent]:
    """用 `Command(resume=...)` 放行被 interrupt 暂停的图。"""
    config = {"configurable": {"thread_id": str(conversation_id)}}
    command = Command(resume={"decision": decision})
    resolved_turn_id = turn_id or f"resume-{uuid.uuid4().hex}"
    with turn_trace(
        user_id=user_id,
        conversation_id=conversation_id,
        turn_id=resolved_turn_id,
        input={"resume": decision},
    ):
        async with aclosing(
            _stream_graph(
                graph,
                command,
                config,
                conversation_id=conversation_id,
                session_id=session_id,
                turn_id=resolved_turn_id,
                queue=queue,
            )
        ) as events:
            async for event in events:
                yield event


def new_turn_id() -> str:
    """日志串联用；路由依赖阶段调用。"""
    return uuid.uuid4().hex
