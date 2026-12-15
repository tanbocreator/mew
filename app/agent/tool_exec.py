"""Agent 一侧的工具执行外壳。

与 ch02 的 `routers/chat.py::_execute_tool` 同语义：未知工具回一句人话、
`query_faq` 用更长的 RAG 超时且不重试、两个 contextvar 在 finally 里还原。
搬到这里是为了让路由不再认识工具，也让 ReAct 循环可以被单测直接驱动。

`build_trace_rows` 决定哪些调用进 MySQL：`suggest_actions` 是纯 UI 通道，
不落；`not_found/refused` 那对不落（用户 2026-10-19 的规矩）；故障照写。
assistant 行的 `tool_calls` 只保留真正落地的调用，保证 tool_call_id 闭合。
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import replace

from langchain_core.messages import AIMessage

from app.config import settings
from app.context.tokens import estimate_text_tokens, truncate_to_tokens
from app.repositories.messages import MessageRow
from app.agent.tools import suggest_actions
from app.tools import engine
from app.tools.catalog import catalog
from app.tools.runner import (
    ToolOutcome,
    TurnArtifacts,
    current_conversation_id,
    current_turn_artifacts,
    set_current_conversation,
)
from app.tools.spec import spec_from_tool

logger = logging.getLogger(__name__)


def wire_tool_call(call: dict) -> dict:
    """LangChain tool_call → 落库用的 OpenAI 线格式（arguments 是字符串）。"""
    return {
        "id": call["id"],
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": json.dumps(call["args"], ensure_ascii=False),
        },
    }


async def execute_tool(
    tool_call: dict,
    conversation_id: int,
    artifacts: TurnArtifacts,
    *,
    allow_write: bool = False,
) -> ToolOutcome:
    """执行一个调用；未知工具、超时、参数错误都变成 `ToolOutcome`。"""
    name = tool_call["name"]
    if name == "suggest_actions":
        # 元工具不在 catalog 里（不进注册中心、不落审计/轨迹）。
        spec = spec_from_tool(suggest_actions, source="builtin")
    else:
        spec = catalog.get(name)
    if spec is None:
        available = "、".join(item.name for item in catalog.specs())
        return ToolOutcome(
            tool_call_id=tool_call.get("id") or "",
            name=name,
            ok=False,
            content=(
                f"没有名为 {name} 的工具。"
                f"可用的工具是：{available}。"
            ),
            elapsed_ms=0,
        )

    conversation_token = set_current_conversation(conversation_id)
    artifacts_token = current_turn_artifacts.set(artifacts)
    try:
        outcome = await engine.execute(
            tool_call,
            conversation_id=conversation_id,
            allow_write=allow_write,
            artifacts=artifacts,
            spec=spec,
        )
    finally:
        current_turn_artifacts.reset(artifacts_token)
        current_conversation_id.reset(conversation_token)
    return _cap_outcome(outcome)


def _cap_outcome(outcome: ToolOutcome) -> ToolOutcome:
    """工具结果按 `TOOL_RESULT_MAX_TOKENS` 截断，State/MySQL/模型视图一致。

    大工具结果会直接撑爆层 1 的原文预算；截断是上下文策略，代价是审计里
    也看不到尾部。所有工具（含失败文案）都过这一道。
    """
    limit = settings.tool_result_max_tokens
    if estimate_text_tokens(outcome.content) <= limit:
        return outcome
    return replace(
        outcome,
        content=truncate_to_tokens(
            outcome.content,
            limit,
            marker="\n[工具结果过长，已截断]",
        ),
    )


def build_trace_rows(
    conversation_id: int,
    ai_message: AIMessage,
    outcomes: Sequence[ToolOutcome],
) -> list[MessageRow]:
    """把一次工具回合变成可落库的 `assistant(tool_calls)` + `tool` 行。

    过滤规则见模块 docstring。一个可用调用都没有就返回空列表——整对不落，
    不留悬空 tool_call。
    """
    usable = [
        outcome
        for outcome in outcomes
        if outcome.name != "suggest_actions"
        and not outcome.not_found
        and not outcome.refused
    ]
    if not usable:
        return []

    usable_ids = {outcome.tool_call_id for outcome in usable}
    calls = [
        wire_tool_call(call)
        for call in ai_message.tool_calls
        if call["id"] in usable_ids
    ]
    if not calls:
        return []

    rows = [
        MessageRow(
            conversation_id,
            "assistant",
            ai_message.text or None,
            calls,
            None,
        )
    ]
    rows.extend(
        MessageRow(conversation_id, "tool", outcome.content, None, outcome.tool_call_id)
        for outcome in usable
    )
    return rows
