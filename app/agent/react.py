"""Agent 节点内的手写 ReAct 循环。

这就是 `scripts/bare_agent_loop.py` 那个循环加上生产所需的东西：

- 流式 token（`chunk.text` 逐片推给 SSE）；
- 多步工具、单步多工具、单步截断、非法调用按故障回灌；
- 步数 / 累计 token / 单次输出三层预算；
- `suggest_actions` 元工具拦截：只推 UI 动作，不推工具徽章、不落轨迹；
- `tool_trace` 内部事件：路由层收到就立刻把这一对工具轨迹投写队列。

不 import LangGraph——它是图里的一个节点，不是一个子图。
"""

import logging

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from app.agent.deps import AgentDeps, Emit
from app.agent.state import ChatState
from app.agent.tool_exec import build_trace_rows, execute_tool
from app.agent.tools import AGENT_TOOLS
from app.config import settings
from app.prompts.customer_service import render_system_message
from app.prompts.refund import REFUND_ADDENDUM
from app.prompts.workflow import (
    AGENT_ADDENDUM,
    AGENT_BUDGET_REPLY,
    EMPTY_REPLY_FAIL,
    EMPTY_REPLY_OK,
)
from app.tools.runner import (
    ToolOutcome,
    TurnArtifacts,
    ensure_tool_call_id,
)

logger = logging.getLogger(__name__)

_ACTION_ORDER = ("transfer_human", "create_ticket")
_ACTION_LABELS = {"transfer_human": "转人工", "create_ticket": "建工单"}


_ORDER_PROMPT_FIELDS = (
    ("order_id", "订单号"),
    ("product", "商品"),
    ("category", "品类"),
    ("status", "状态"),
    ("created_at", "下单时间"),
    ("signed_at", "签收时间"),
    ("amount", "金额"),
)


def _format_order_for_prompt(order: dict) -> str:
    lines = []
    for key, label in _ORDER_PROMPT_FIELDS:
        value = order.get(key)
        if value is not None:
            lines.append(f"- {label}：{value}")
    return "\n".join(lines)


def _system_prompt(state: ChatState, max_steps: int) -> str:
    """主 Prompt + 本章附加规则 + 订单信息 + 证据 + 退款判断规则。"""
    parts = [
        render_system_message().content,
        AGENT_ADDENDUM.format(max_steps=max_steps),
    ]
    order = state.get("refund_order")
    if order:
        parts.append(
            "# 本轮订单信息（系统查询结果，权威数据，不要改写）\n"
            + _format_order_for_prompt(order)
        )
    evidence = state.get("evidence")
    if evidence:
        parts.append("# 本轮知识库检索结果\n" + evidence)
    if state.get("exit_route") == "refund":
        parts.append(REFUND_ADDENDUM)
    return "\n\n".join(parts)


def _merge_actions(existing: list[dict], args: dict) -> list[dict]:
    """元工具参数 → 前端按钮；按固定顺序去重。"""
    by_id = {item["id"]: item for item in existing}
    for action_id in args.get("actions") or []:
        label = _ACTION_LABELS.get(action_id)
        if label is None:
            continue
        item = {"id": action_id, "label": label}
        if action_id == "create_ticket":
            item["ticket_type"] = args.get("ticket_type") or "售后"
        by_id[action_id] = item
    return [by_id[action_id] for action_id in _ACTION_ORDER if action_id in by_id]


def _empty_reply(outcomes: list[ToolOutcome]) -> str:
    """模型一个字没吐时按最后一次工具成败选兜底，不让页面留空白。"""
    if not outcomes:
        return EMPTY_REPLY_OK
    last = outcomes[-1]
    if last.ok and not last.not_found and not last.refused:
        return EMPTY_REPLY_OK
    return EMPTY_REPLY_FAIL


def _citation_payload(citations) -> list[dict]:
    return [
        {
            "n": citation.n,
            "chunk_id": citation.chunk_id,
            "category": citation.category,
            "section_path": citation.section_path,
            "question": citation.question,
            "answer": citation.answer,
        }
        for citation in citations
    ]


def _budget_result(
    produced: list,
    actions: list[dict],
    steps: int,
    tool_calls: int,
    used: int,
    emit: Emit,
) -> dict:
    """超步数/超预算的统一收尾：固定话术 + 转人工建议。"""
    final_text = AGENT_BUDGET_REPLY
    produced.append(AIMessage(final_text))
    emit({"type": "token", "text": final_text})

    if not any(item["id"] == "transfer_human" for item in actions):
        actions = [
            *actions,
            {"id": "transfer_human", "label": "转人工"},
        ]
    emit({"type": "actions", "items": actions})

    return {
        "messages": produced,
        "reply": final_text,
        "actions": actions,
        "agent_steps": steps,
        "agent_tool_calls": tool_calls,
        "approximate_tokens": used,
    }


async def run_react_loop(
    deps: AgentDeps,
    state: ChatState,
    emit: Emit,
    *,
    max_steps: int | None = None,
    token_budget: int | None = None,
    max_tool_calls_per_step: int | None = None,
) -> dict:
    """执行一轮 Agent；返回可直接并入 `ChatState` 的增量。"""
    steps_limit = settings.agent_max_steps if max_steps is None else max_steps
    budget = settings.agent_token_budget if token_budget is None else token_budget
    per_step = (
        settings.agent_max_tool_calls_per_step
        if max_tool_calls_per_step is None
        else max_tool_calls_per_step
    )

    system_text = _system_prompt(state, steps_limit)
    available = max(
        256,
        settings.context_token_budget
        - count_tokens_approximately([SystemMessage(system_text)]),
    )
    trimmed = trim_messages(
        list(state.get("messages", [])),
        max_tokens=available,
        token_counter="approximate",
        strategy="last",
        start_on="human",
        allow_partial=False,
    )
    work = [SystemMessage(system_text), *trimmed]

    produced: list = []
    artifacts = TurnArtifacts()
    actions: list[dict] = []
    outcomes: list[ToolOutcome] = []
    conversation_id = state.get("conversation_id")
    steps = 0
    tool_calls = 0
    used = count_tokens_approximately(work)

    for step in range(1, steps_limit + 1):
        steps = step
        accumulated = None
        preamble_parts: list[str] = []

        bound = deps.model.bind_tools(
            AGENT_TOOLS, max_tokens=settings.agent_max_output_tokens
        )
        async for chunk in bound.astream(work):
            accumulated = chunk if accumulated is None else accumulated + chunk
            text = chunk.text
            if text:
                preamble_parts.append(text)
                emit({"type": "token", "text": text})

        ai = accumulated or AIMessage("")
        valid_calls = list(ai.tool_calls or [])
        invalid_calls = list(getattr(ai, "invalid_tool_calls", []) or [])
        if invalid_calls and valid_calls:
            logger.warning(
                "模型同时给了 %d 个非法工具调用，已丢弃",
                len(invalid_calls),
            )

        if not valid_calls:
            if invalid_calls:
                bad = invalid_calls[0]
                call = ensure_tool_call_id(
                    {
                        "name": bad.get("name") or "未知工具",
                        "args": {},
                        "id": bad.get("id"),
                        "type": "tool_call",
                    }
                )

                outcome = ToolOutcome(
                    tool_call_id=call["id"],
                    name=call["name"],
                    ok=False,
                    content=(
                        f"工具 {call['name']} 的参数无法解析，这次没有查成。"
                        "请如实告诉用户暂时查不到，不要凭常识推测。"
                    ),
                    elapsed_ms=0,
                )
                emit(
                    {
                        "type": "tool_start",
                        "name": call["name"],
                        "args": {},
                    }
                )
                emit(
                    {
                        "type": "tool_end",
                        "name": call["name"],
                        "ok": False,
                        "not_found": False,
                        "refused": False,
                        "elapsed_ms": 0,
                    }
                )
                ai_message = AIMessage(
                    "".join(preamble_parts), tool_calls=[call]
                )
                tool_message = ToolMessage(
                    outcome.content, tool_call_id=call["id"]
                )
                work.extend([ai_message, tool_message])
                produced.extend([ai_message, tool_message])
                outcomes.append(outcome)
                tool_calls += 1

                rows = build_trace_rows(
                    conversation_id, ai_message, [outcome]
                )
                if rows:
                    emit({"type": "tool_trace", "rows": rows})

                used = count_tokens_approximately(work)
                if used > budget:
                    return _budget_result(
                        produced, actions, steps, tool_calls, used, emit
                    )
                continue

            final_text = "".join(preamble_parts) or _empty_reply(outcomes)
            final_message = AIMessage(final_text)
            produced.append(final_message)
            if not preamble_parts:
                emit({"type": "token", "text": final_text})

            used = count_tokens_approximately(work)
            return {
                "messages": produced,
                "reply": final_text,
                "actions": actions,
                "agent_steps": steps,
                "agent_tool_calls": tool_calls,
                "approximate_tokens": used,
            }

        calls = valid_calls[:per_step]
        if len(valid_calls) > len(calls):
            logger.warning(
                "模型一步给了 %d 个工具调用，只执行前 %d 个，丢弃 %r",
                len(valid_calls),
                len(calls),
                [call["name"] for call in valid_calls[len(calls) :]],
            )

        calls = [ensure_tool_call_id(call) for call in calls]
        preamble = "".join(preamble_parts)
        ai_message = AIMessage(preamble, tool_calls=calls)
        work.append(ai_message)
        produced.append(ai_message)

        step_outcomes: list[ToolOutcome] = []
        for call in calls:
            if call["name"] == "suggest_actions":
                outcome = await execute_tool(
                    call, conversation_id, artifacts
                )
                if outcome.ok:
                    actions = _merge_actions(actions, call.get("args") or {})
                    emit({"type": "actions", "items": actions})
            else:
                emit(
                    {
                        "type": "tool_start",
                        "name": call["name"],
                        "args": call.get("args") or {},
                    }
                )
                outcome = await execute_tool(
                    call, conversation_id, artifacts
                )
                emit(
                    {
                        "type": "tool_end",
                        "name": call["name"],
                        "ok": outcome.ok,
                        "not_found": outcome.not_found,
                        "refused": outcome.refused,
                        "elapsed_ms": outcome.elapsed_ms,
                    }
                )
            tool_calls += 1
            step_outcomes.append(outcome)
            tool_message = ToolMessage(
                outcome.content, tool_call_id=call["id"]
            )
            work.append(tool_message)
            produced.append(tool_message)

        outcomes.extend(step_outcomes)

        rows = build_trace_rows(conversation_id, ai_message, step_outcomes)
        if rows:
            emit({"type": "tool_trace", "rows": rows})

        if artifacts.citations:
            emit(
                {
                    "type": "citations",
                    "items": _citation_payload(artifacts.citations),
                }
            )
            artifacts.citations = []

        used = count_tokens_approximately(work)
        if used > budget:
            return _budget_result(
                produced, actions, steps, tool_calls, used, emit
            )

    return _budget_result(
        produced, actions, steps, tool_calls, used, emit
    )
