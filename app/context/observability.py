"""上下文可观测：`model_ctx` / `history_ctx` / 预算日志（ch07 spec §12）。

日志是给人 grep 的，不是给机器解析的：首行固定带
`conversation/turn/window_count/tokens~`，下面是摘要全文和逐条消息。
`model_ctx` 在每次调模型前打一次，`history_ctx` 每轮打一次（含闲聊轮）。
"""

import json
import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from app.context.budget import ContextBudget, format_budget_breakdown
from app.context.tokens import estimate_message_tokens

logger = logging.getLogger("app.context")

_ROLE_BY_TYPE = {
    HumanMessage: "user",
    AIMessage: "assistant",
    ToolMessage: "tool",
    SystemMessage: "system",
}


def _role(message: BaseMessage) -> str:
    return _ROLE_BY_TYPE.get(type(message), message.type)


def render_message_block(messages: Sequence[BaseMessage]) -> str:
    """逐条渲染：[i] role=... id=<db_id或消息 id> tokens~... content=..."""
    lines: list[str] = []
    for index, message in enumerate(messages):
        extra_kwargs = getattr(message, "additional_kwargs", None) or {}
        db_id = extra_kwargs.get("db_id")
        ident = db_id if db_id is not None else (message.id or "-")
        extras: list[str] = []
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            extras.append(
                "tool_calls=" + json.dumps(tool_calls, ensure_ascii=False)
            )
        if isinstance(message, ToolMessage) and message.tool_call_id:
            extras.append(f"tool_call_id={message.tool_call_id}")
        suffix = (" " + " ".join(extras)) if extras else ""
        content = message.text if isinstance(message.text, str) else str(
            message.content
        )
        lines.append(
            f"[{index}] role={_role(message)} id={ident} "
            f"tokens~{estimate_message_tokens(message)}{suffix} "
            f"content={content}"
        )
    return "\n".join(lines)


def log_history_ctx(
    *, conversation_id: int, turn_id: str, history_ctx: dict[str, Any]
) -> None:
    """指代消解/意图识别共用的摘要 + 滑窗；每轮必打。"""
    logger.info(
        "history_ctx conversation=%s turn=%s window_count=%s tokens~%s\n"
        "summary:\n%s\nwindow:\n%s",
        conversation_id,
        turn_id,
        history_ctx.get("count", 0),
        history_ctx.get("tokens", 0),
        history_ctx.get("summary", ""),
        history_ctx.get("text", ""),
    )


def log_model_ctx(
    *,
    conversation_id: int,
    turn_id: str,
    step: int,
    messages: Sequence[BaseMessage],
    summary: str,
    tokens: int,
) -> None:
    """主 Agent 每次调模型前打实际发出的上下文。"""
    logger.info(
        "model_ctx conversation=%s turn=%s step=%s window_count=%s tokens~%s\n"
        "summary:\n%s\nmessages:\n%s",
        conversation_id,
        turn_id,
        step,
        len(messages),
        tokens,
        summary,
        render_message_block(messages),
    )


def log_budget(budget: ContextBudget, *, prefix: str = "context_budget") -> None:
    """启动/请求期打印预算分解；不足时由调用方另行 error。"""
    logger.info("%s %s", prefix, format_budget_breakdown(budget))
