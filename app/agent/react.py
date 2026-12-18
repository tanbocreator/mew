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
from dataclasses import replace

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)

from app.agent.deps import AgentDeps, Emit
from app.agent.state import ChatState, ensure_message_id
from app.agent.tool_exec import build_trace_rows, execute_tool
from app.config import settings
from app.context.assembly import (
    build_agent_context,
    build_dynamic_message,
    build_static_system,
)
from app.context.observability import log_model_ctx
from app.context.tokens import estimate_messages_tokens
from app.prompts.workflow import (
    AGENT_BUDGET_REPLY,
    EMPTY_REPLY_FAIL,
    EMPTY_REPLY_OK,
)
from app.tools.catalog import catalog
from app.tools.runner import (
    ToolOutcome,
    TurnArtifacts,
    ensure_tool_call_id,
)

logger = logging.getLogger(__name__)

_ACTION_ORDER = ("transfer_human", "create_ticket")
_ACTION_LABELS = {"transfer_human": "转人工", "create_ticket": "建工单"}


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


def _fallback_work(
    static_system: BaseMessage,
    state: ChatState,
    current_user: BaseMessage,
    *,
    summary_text: str,
    evidence: str | None,
    order: dict | None,
    refund: bool,
    turn_tail: list[BaseMessage],
) -> list[BaseMessage]:
    """历史读失败时的降级视图：State 尾部 + 当前 user + 合并背景 + 本轮尾部。

    不再走 `build_agent_context`——State 消息没有 `db_id`，层规划会抛。
    尾部按 `layer1_budget` 从后往前保留，最后把起点推到 HumanMessage，
    不把半轮工具组发给上游。`turn_tail` 是续跑段本轮已产生的工具对。
    """
    budget = state.get("layer1_budget") or settings.context_turn_tokens
    all_messages = list(state.get("messages", []))
    human_index = None
    for index in range(len(all_messages) - 1, -1, -1):
        if isinstance(all_messages[index], HumanMessage):
            human_index = index
            break
    prior = (
        all_messages[:human_index]
        if human_index is not None
        else all_messages
    )
    tail: list[BaseMessage] = []
    used = 0
    for message in reversed(prior):
        cost = estimate_messages_tokens([message])
        if tail and used + cost > budget:
            break
        tail.append(message)
        used += cost
    tail.reverse()
    while tail and not isinstance(tail[0], HumanMessage):
        tail.pop(0)

    dynamic = build_dynamic_message(
        summary=summary_text,
        evidence=evidence,
        order=order,
        refund=refund,
    )
    work = [static_system, *tail, current_user]
    if dynamic is not None:
        work.append(dynamic)
    work.extend(turn_tail)
    return work


def _with_snapshot(update: dict, artifacts: TurnArtifacts) -> dict:
    """把本轮 query_faq 的检索快照带回 state（没有就不加键）。"""
    if artifacts.retrieval_snapshot is not None:
        update["retrieval_snapshot"] = artifacts.retrieval_snapshot
    return update


def _budget_result(
    produced: list,
    actions: list[dict],
    steps: int,
    tool_calls: int,
    used: int,
    emit: Emit,
    snapshot: list[dict] | None = None,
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

    update = {
        "messages": produced,
        "reply": final_text,
        "actions": actions,
        "agent_steps": steps,
        "agent_tool_calls": tool_calls,
        "approximate_tokens": used,
    }
    if snapshot is not None:
        update["retrieval_snapshot"] = snapshot
    return update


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

    static_system = build_static_system(steps_limit)
    messages = list(state.get("messages", []))
    # 从末尾找最后一条 HumanMessage：续跑轮尾部是 AIMessage(tool_calls) +
    # ToolMessage，不能假设 `messages[-1]` 是当前 user。
    human_index = None
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            human_index = index
            break
    if human_index is not None:
        current_user = messages[human_index]
        turn_tail = messages[human_index + 1 :]
    else:
        current_user = HumanMessage(state.get("user_message", ""))
        turn_tail = []
    history_ctx = state.get("history_ctx", {}) or {}
    summary_text = history_ctx.get("summary", "")
    evidence = state.get("evidence")
    order = state.get("refund_order")
    refund = state.get("exit_route") == "refund"
    conversation_id = state.get("conversation_id")

    def _context(history: list[BaseMessage]):
        context = build_agent_context(
            static_system=static_system,
            history=history,
            current_user=current_user,
            summary_upto_msg_id=state.get("summary_upto_msg_id"),
            layer1_from_msg_id=state.get("layer1_from_msg_id"),
            summary_text=summary_text,
            evidence=evidence,
            order=order,
            refund=refund,
            assistant_prefix_chars=settings.context_assistant_prefix_chars,
            model_window=settings.model_context_window,
            max_output_tokens=settings.max_output_tokens,
        )
        if not turn_tail:
            return context
        merged = [*context.messages, *turn_tail]
        return replace(
            context,
            messages=merged,
            window_count=context.window_count + len(turn_tail),
            tokens=estimate_messages_tokens(merged),
        )

    if deps.load_history is None:
        work = _context([]).messages
    else:
        try:
            history = await deps.load_history(
                conversation_id,
                state.get("summary_upto_msg_id"),
                state.get("layer1_from_msg_id"),
                state.get("current_user_msg_id"),
            )
        except Exception as exc:  # noqa: BLE001 - 历史读失败不能让整轮失败
            logger.warning(
                "history_fallback conversation=%s error=%s",
                conversation_id,
                exc,
            )
            work = _fallback_work(
                static_system,
                state,
                current_user,
                summary_text=summary_text,
                evidence=evidence,
                order=order,
                refund=refund,
                turn_tail=turn_tail,
            )
        else:
            context = _context(history)
            work = context.messages
            if context.hard_trimmed:
                logger.warning(
                    "context_hard_trim conversation=%s dropped oldest layer1 groups",
                    conversation_id,
                )

    produced: list = []
    artifacts = TurnArtifacts()
    actions: list[dict] = []
    outcomes: list[ToolOutcome] = []
    steps = 0
    tool_calls = 0
    # ch08：本轮可绑定的工具来自 catalog 快照（含 MCP 工具）+ suggest_actions。
    agent_tools = deps.agent_tools_for(state.get("tool_snapshot"))
    used = estimate_messages_tokens(work)
    # AGENT_TOKEN_BUDGET 是「这一轮循环新增多少」的预算，不是整个上下文
    # 的绝对上限。ch07 把历史预算提到 60k 后，拿绝对 used 比 12k 会把所有
    # 用工具的轮直接打成预算兜底；增量才是循环真正的消耗。
    initial_used = used

    for step in range(1, steps_limit + 1):
        steps = step
        accumulated = None
        preamble_parts: list[str] = []

        log_model_ctx(
            conversation_id=conversation_id or 0,
            turn_id=state.get("turn_id") or "",
            step=step,
            messages=work,
            summary=summary_text,
            tokens=estimate_messages_tokens(work),
        )
        bound = deps.model.bind_tools(
            agent_tools, max_tokens=settings.agent_max_output_tokens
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

                used = estimate_messages_tokens(work)
                if used - initial_used > budget:
                    return _budget_result(
                        produced,
                        actions,
                        steps,
                        tool_calls,
                        used,
                        emit,
                        artifacts.retrieval_snapshot,
                    )
                continue

            final_text = "".join(preamble_parts) or _empty_reply(outcomes)
            final_message = AIMessage(final_text)
            produced.append(final_message)
            if not preamble_parts:
                emit({"type": "token", "text": final_text})

            used = estimate_messages_tokens(work)
            return _with_snapshot(
                {
                    "messages": produced,
                    "reply": final_text,
                    "actions": actions,
                    "agent_steps": steps,
                    "agent_tool_calls": tool_calls,
                    "approximate_tokens": used,
                },
                artifacts,
            )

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
        write_calls = [
            call
            for call in calls
            if (spec := catalog.get(call["name"])) is not None
            and spec.permission == "write"
        ]
        if write_calls:
            # 整步挂起：写工具不在循环里执行，交给 confirm_ticket 节点。
            ensure_message_id(ai_message)
            work.append(ai_message)
            produced.append(ai_message)
            used = estimate_messages_tokens(work)
            return _with_snapshot(
                {
                    "messages": produced,
                    "reply": None,
                    "actions": actions,
                    "agent_steps": steps,
                    "agent_tool_calls": tool_calls,
                    "approximate_tokens": used,
                    "pending_write": {
                        "calls": calls,
                        "ai_message_id": ai_message.id,
                        "preamble": preamble,
                        "stage": "awaiting_confirmation",
                    },
                },
                artifacts,
            )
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

        used = estimate_messages_tokens(work)
        if used - initial_used > budget:
            return _budget_result(
                produced,
                actions,
                steps,
                tool_calls,
                used,
                emit,
                artifacts.retrieval_snapshot,
            )

    return _budget_result(
        produced,
        actions,
        steps,
        tool_calls,
        used,
        emit,
        artifacts.retrieval_snapshot,
    )
