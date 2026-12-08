"""Agent 节点内的 ReAct 循环：多步、截断、非法调用、停止预算、元工具。"""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.react import run_react_loop
from app.agent.tool_exec import build_trace_rows, execute_tool, wire_tool_call
from app.config import settings
from app.context.tokens import estimate_text_tokens
from app.prompts.workflow import (
    AGENT_BUDGET_REPLY,
    EMPTY_REPLY_FAIL,
    EMPTY_REPLY_OK,
)
from app.tools.runner import ToolOutcome, TurnArtifacts
from tests.agent_fakes import (
    ScriptedChatModel,
    call_chunks,
    invalid_call_chunks,
    make_deps,
    text_chunks,
)


def _state(message: str = "查一下订单 1001"):
    return {
        "messages": [HumanMessage(message, id="h1")],
        "user_message": message,
        "turn_id": "t",
        "conversation_id": 1,
    }


async def _run(scripts, **kwargs):
    model = ScriptedChatModel(scripts)
    events: list[dict] = []
    result = await run_react_loop(
        make_deps(model=model), _state(), events.append, **kwargs
    )
    return result, events, model


def _outcome(
    name: str = "query_order",
    call_id: str = "c1",
    *,
    ok: bool = True,
    not_found: bool = False,
    refused: bool = False,
) -> ToolOutcome:
    return ToolOutcome(
        tool_call_id=call_id,
        name=name,
        ok=ok,
        content="工具返回",
        elapsed_ms=1,
        not_found=not_found,
        refused=refused,
    )


def _ai_message(calls: list[tuple[str, str]]) -> AIMessage:
    return AIMessage(
        "查一下",
        tool_calls=[
            {
                "name": name,
                "args": {"order_id": "1001"},
                "id": call_id,
                "type": "tool_call",
            }
            for name, call_id in calls
        ],
    )


@pytest.mark.asyncio
async def test_large_initial_context_does_not_consume_loop_budget():
    """ch07 默认历史预算 60k；12k 的 AGENT_TOKEN_BUDGET 只能算循环增量。"""
    history = []
    for index in range(120):
        history.append(
            HumanMessage("长" * 50, additional_kwargs={"db_id": index * 2 + 1})
        )
        history.append(
            AIMessage("答" * 50, additional_kwargs={"db_id": index * 2 + 2})
        )

    async def load_history(*args):
        return history

    model = ScriptedChatModel(
        [
            call_chunks(("query_order", '{"order_id": "1001"}', "c1")),
            text_chunks("工具查到的答案"),
        ]
    )

    result = await run_react_loop(
        make_deps(model=model, load_history=load_history),
        _state(),
        lambda event: None,
    )

    assert result["reply"] == "工具查到的答案"
    assert result["agent_steps"] == 2


@pytest.mark.asyncio
async def test_agent_uses_assembly_order_and_logs_model_ctx(caplog):
    async def load_history(*args):
        return [
            HumanMessage("旧问题", additional_kwargs={"db_id": 1}),
            AIMessage("旧回答", additional_kwargs={"db_id": 2}),
        ]

    model = ScriptedChatModel([text_chunks("新回答")])

    with caplog.at_level("INFO", logger="app.context"):
        result = await run_react_loop(
            make_deps(model=model, load_history=load_history),
            _state(),
            lambda event: None,
        )

    sent = model.received[0]
    assert sent[0].type == "system"
    assert [message.content for message in sent[1:3]] == ["旧问题", "旧回答"]
    assert sent[-1].content == "查一下订单 1001"
    assert result["reply"] == "新回答"
    assert "model_ctx" in caplog.text
    assert "旧问题" in caplog.text


@pytest.mark.asyncio
async def test_evidence_goes_to_dynamic_message_not_system(caplog):
    model = ScriptedChatModel([text_chunks("有依据的回答")])
    state = {
        **_state("这单能退吗"),
        "evidence": "[1] 政策：签收 7 天内可退",
        "exit_route": "business",
    }

    with caplog.at_level("INFO", logger="app.context"):
        await run_react_loop(
            make_deps(model=model), state, lambda event: None
        )

    sent = model.received[0]
    assert "本轮知识库检索结果" not in sent[0].content
    assert "[1] 政策：签收 7 天内可退" in sent[-1].content
    assert sent[-1].type == "human"


@pytest.mark.asyncio
async def test_history_load_failure_falls_back_without_crashing(caplog):
    async def broken(*args):
        raise RuntimeError("库挂了")

    model = ScriptedChatModel([text_chunks("仍然回答")])

    with caplog.at_level("WARNING", logger="app.agent.react"):
        result = await run_react_loop(
            make_deps(model=model, load_history=broken),
            _state(),
            lambda event: None,
        )

    assert result["reply"] == "仍然回答"
    assert model.received[0][0].type == "system"
    assert model.received[0][-1].content == "查一下订单 1001"
    assert "history_fallback" in caplog.text


@pytest.mark.asyncio
async def test_tool_result_is_capped(monkeypatch):
    async def fake_run_tool(tool, call, **kwargs):
        return ToolOutcome(
            tool_call_id=call["id"],
            name=tool.name,
            ok=True,
            content="长" * 5000,
            elapsed_ms=0,
        )

    monkeypatch.setattr("app.agent.tool_exec.run_tool", fake_run_tool)
    call = {
        "name": "query_order",
        "args": {"order_id": "1001"},
        "id": "c1",
        "type": "tool_call",
    }

    outcome = await execute_tool(call, 1, TurnArtifacts())

    assert estimate_text_tokens(outcome.content) <= settings.tool_result_max_tokens
    assert "工具结果过长" in outcome.content


@pytest.mark.asyncio
async def test_single_tool_call_then_answer():
    result, events, _ = await _run(
        [
            call_chunks(("query_order", '{"order_id": "1001"}', "c1")),
            text_chunks("订单已发货"),
        ]
    )

    assert result["agent_steps"] == 2
    assert result["agent_tool_calls"] == 1
    assert result["reply"] == "订单已发货"
    assert [e["name"] for e in events if e["type"] == "tool_start"] == [
        "query_order"
    ]
    assert [e["name"] for e in events if e["type"] == "tool_end"] == [
        "query_order"
    ]
    assert any(e["type"] == "tool_trace" for e in events)
    assert result["messages"][-1].content == "订单已发货"


@pytest.mark.asyncio
async def test_multi_step_order_then_logistics():
    result, events, _ = await _run(
        [
            call_chunks(("query_order", '{"order_id": "1001"}', "c1")),
            call_chunks(("query_logistics", '{"order_id": "1001"}', "c2")),
            text_chunks("订单已发货，物流运输中"),
        ]
    )

    assert result["agent_steps"] == 3
    assert result["agent_tool_calls"] == 2
    assert [e["name"] for e in events if e["type"] == "tool_start"] == [
        "query_order",
        "query_logistics",
    ]
    assert result["reply"] == "订单已发货，物流运输中"


@pytest.mark.asyncio
async def test_multiple_tool_calls_in_one_step():
    result, events, _ = await _run(
        [
            call_chunks(
                ("query_order", '{"order_id": "1001"}', "c1"),
                ("query_logistics", '{"order_id": "1001"}', "c2"),
            ),
            text_chunks("订单和物流都查到了"),
        ]
    )

    assert result["agent_steps"] == 2
    assert result["agent_tool_calls"] == 2
    names = [e["name"] for e in events if e["type"] == "tool_start"]
    assert names == ["query_order", "query_logistics"]
    trace = [e for e in events if e["type"] == "tool_trace"][0]
    assert [row.role for row in trace["rows"]] == [
        "assistant",
        "tool",
        "tool",
    ]


@pytest.mark.asyncio
async def test_extra_tool_calls_truncated():
    result, events, _ = await _run(
        [
            call_chunks(
                ("query_order", '{"order_id": "1001"}', "c1"),
                ("query_logistics", '{"order_id": "1001"}', "c2"),
                ("query_order", '{"order_id": "1002"}', "c3"),
                ("query_logistics", '{"order_id": "1002"}', "c4"),
            ),
            text_chunks("只查了前两个"),
        ],
        max_tool_calls_per_step=2,
    )

    assert result["agent_tool_calls"] == 2
    assert [e["name"] for e in events if e["type"] == "tool_start"] == [
        "query_order",
        "query_logistics",
    ]
    trace = [e for e in events if e["type"] == "tool_trace"][0]
    assert len(trace["rows"]) == 3


@pytest.mark.asyncio
async def test_invalid_tool_call_is_fault():
    result, events, _ = await _run(
        [
            invalid_call_chunks(),
            text_chunks("这次没查成"),
        ]
    )

    starts = [e for e in events if e["type"] == "tool_start"]
    ends = [e for e in events if e["type"] == "tool_end"]
    assert starts and starts[0]["name"] == "query_order"
    assert ends and ends[0]["ok"] is False
    trace = [e for e in events if e["type"] == "tool_trace"][0]
    assert [row.role for row in trace["rows"]] == ["assistant", "tool"]
    assert result["reply"] == "这次没查成"


@pytest.mark.asyncio
async def test_unknown_tool_name_returns_failure():
    result, events, _ = await _run(
        [
            call_chunks(("nope", "{}", "c1")),
            text_chunks("这项信息查不到"),
        ]
    )

    ends = [e for e in events if e["type"] == "tool_end"]
    assert ends[0]["ok"] is False
    assert "没有名为 nope 的工具" in result["messages"][-2].content


@pytest.mark.asyncio
async def test_empty_answer_uses_fallback_after_success():
    result, _, _ = await _run(
        [
            call_chunks(("query_order", '{"order_id": "1001"}', "c1")),
            text_chunks(""),
        ]
    )

    assert result["reply"] == EMPTY_REPLY_OK


@pytest.mark.asyncio
async def test_empty_answer_uses_fallback_after_failure():
    result, _, _ = await _run(
        [
            call_chunks(("nope", "{}", "c1")),
            text_chunks(""),
        ]
    )

    assert result["reply"] == EMPTY_REPLY_FAIL


@pytest.mark.asyncio
async def test_max_steps_stops_with_transfer_action():
    result, events, _ = await _run(
        [
            call_chunks(("query_order", '{"order_id": "1001"}', "c1")),
            call_chunks(("query_order", '{"order_id": "1002"}', "c2")),
            call_chunks(("query_order", '{"order_id": "1003"}', "c3")),
        ],
        max_steps=2,
    )

    assert result["agent_steps"] == 2
    assert result["reply"] == AGENT_BUDGET_REPLY
    assert [item["id"] for item in result["actions"]] == ["transfer_human"]
    assert any(
        e["type"] == "actions" and e["items"][0]["id"] == "transfer_human"
        for e in events
    )


@pytest.mark.asyncio
async def test_token_budget_stops():
    result, _, _ = await _run(
        [
            call_chunks(("query_order", '{"order_id": "1001"}', "c1")),
            text_chunks("不应该走到这里"),
        ],
        token_budget=1,
    )

    assert result["agent_steps"] == 1
    assert result["reply"] == AGENT_BUDGET_REPLY
    assert [item["id"] for item in result["actions"]] == ["transfer_human"]


@pytest.mark.asyncio
async def test_suggest_actions_intercepted():
    result, events, _ = await _run(
        [
            call_chunks(
                (
                    "suggest_actions",
                    '{"actions": ["transfer_human"], "reason": "需要人工"}',
                    "s1",
                )
            ),
            text_chunks("您可以点下面的按钮"),
        ]
    )

    assert [item["id"] for item in result["actions"]] == ["transfer_human"]
    assert not [e for e in events if e["type"] in {"tool_start", "tool_end"}]
    assert not [e for e in events if e["type"] == "tool_trace"]
    assert result["reply"] == "您可以点下面的按钮"


def test_wire_tool_call_keeps_arguments_as_json_string():
    wire = wire_tool_call(
        {
            "id": "c1",
            "name": "query_order",
            "args": {"order_id": "1001"},
            "type": "tool_call",
        }
    )

    assert wire["type"] == "function"
    assert wire["function"]["name"] == "query_order"
    assert json.loads(wire["function"]["arguments"]) == {"order_id": "1001"}


def test_trace_rows_pair_usable_tools():
    rows = build_trace_rows(
        1, _ai_message([("query_order", "c1"), ("query_logistics", "c2")]),
        [_outcome("query_order", "c1"), _outcome("query_logistics", "c2")],
    )

    assert [row.role for row in rows] == ["assistant", "tool", "tool"]
    assert [call["id"] for call in rows[0].tool_calls] == ["c1", "c2"]
    assert [row.tool_call_id for row in rows[1:]] == ["c1", "c2"]


def test_trace_rows_exclude_not_found_and_refused():
    rows = build_trace_rows(
        1, _ai_message([("query_order", "c1"), ("query_logistics", "c2")]),
        [
            _outcome("query_order", "c1", not_found=True),
            _outcome("query_logistics", "c2"),
        ],
    )

    assert [call["id"] for call in rows[0].tool_calls] == ["c2"]
    assert [row.tool_call_id for row in rows[1:]] == ["c2"]


def test_trace_rows_exclude_suggest_actions():
    rows = build_trace_rows(
        1, _ai_message([("suggest_actions", "s1"), ("query_order", "c1")]),
        [_outcome("suggest_actions", "s1"), _outcome("query_order", "c1")],
    )

    assert [call["id"] for call in rows[0].tool_calls] == ["c1"]
    assert [row.tool_call_id for row in rows[1:]] == ["c1"]


def test_trace_rows_all_unusable_is_empty():
    rows = build_trace_rows(
        1, _ai_message([("query_faq", "c1"), ("query_logistics", "c2")]),
        [
            _outcome("query_faq", "c1", not_found=True),
            _outcome("query_logistics", "c2", refused=True),
        ],
    )

    assert rows == []


def test_trace_rows_include_faults():
    rows = build_trace_rows(
        1, _ai_message([("query_order", "c1")]),
        [_outcome("query_order", "c1", ok=False)],
    )

    assert [row.role for row in rows] == ["assistant", "tool"]


@pytest.mark.asyncio
async def test_execute_tool_uses_rag_timeout_for_query_faq(monkeypatch):
    captured: dict = {}

    async def fake_run_tool(tool, call, **kwargs):
        captured.update(kwargs)
        return ToolOutcome(
            tool_call_id=call["id"],
            name=tool.name,
            ok=True,
            content="ok",
            elapsed_ms=0,
        )

    monkeypatch.setattr("app.agent.tool_exec.run_tool", fake_run_tool)

    await execute_tool(
        {
            "name": "query_faq",
            "args": {"question": "邮费是多少"},
            "id": "c1",
            "type": "tool_call",
        },
        1,
        TurnArtifacts(),
    )

    assert captured == {
        "timeout_seconds": settings.rag_tool_timeout_seconds,
        "max_retries": 0,
    }
