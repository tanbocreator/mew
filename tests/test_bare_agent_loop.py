"""祛魅热身：裸 ReAct 循环的行为。

只用假模型与确定性 mock 工具，不打上游、不打库。这个脚本不是生产路径，
它存在的意义是给 ch05 的 LangGraph Agent 留一个「重构前长什么样」的对照。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scripts.bare_agent_loop import run_loop


def _call(name: str, order_id: str, call_id: str) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[
            {
                "name": name,
                "args": {"order_id": order_id},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


class ScriptedModel:
    """按脚本逐轮返回 AIMessage；bind_tools 只记录、不改行为。"""

    def __init__(self, script):
        self.script = list(script)
        self.received = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.received.append(list(messages))
        return self.script.pop(0)


class AlwaysToolModel:
    """永远要调工具，用来验最大步数停止。"""

    def __init__(self, name: str = "query_order"):
        self.name = name
        self.calls = 0

    def bind_tools(self, tools):
        self.calls += 1
        return self

    async def ainvoke(self, messages):
        return _call(self.name, "1001", f"loop-{self.calls}")


@pytest.mark.asyncio
async def test_converges_in_one_step():
    model = ScriptedModel([AIMessage("没问题")])

    result = await run_loop(model, [HumanMessage("你好")])

    assert result.stopped == "converged"
    assert result.steps == 1
    assert result.tool_calls == 0
    assert result.final_text == "没问题"


@pytest.mark.asyncio
async def test_executes_tool_and_feeds_result_back():
    model = ScriptedModel(
        [
            _call("query_order", "1001", "c1"),
            AIMessage("订单已发货"),
        ]
    )

    result = await run_loop(model, [HumanMessage("查订单 1001")])

    assert result.steps == 2
    assert result.tool_calls == 1
    assert result.final_text == "订单已发货"
    # 第二次调模型时，工具结果已经回到消息列表里
    second_round = model.received[1]
    assert any(isinstance(m, ToolMessage) for m in second_round)
    assert any(isinstance(m, AIMessage) and m.tool_calls for m in second_round)


@pytest.mark.asyncio
async def test_multi_step_order_then_logistics():
    model = ScriptedModel(
        [
            _call("query_order", "1001", "c1"),
            _call("query_logistics", "1001", "c2"),
            AIMessage("订单已发货，物流运输中"),
        ]
    )

    result = await run_loop(model, [HumanMessage("先查订单再查物流")])

    names = [
        call["name"]
        for message in result.messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    assert names == ["query_order", "query_logistics"]
    assert result.steps == 3
    assert result.tool_calls == 2
    assert result.stopped == "converged"


@pytest.mark.asyncio
async def test_stops_at_max_steps():
    model = AlwaysToolModel()

    result = await run_loop(model, [HumanMessage("一直查")], max_steps=2)

    assert result.stopped == "max_steps"
    assert result.steps == 2
    assert result.tool_calls == 2
    assert result.final_text == ""
