"""祛魅热身：不引框架，手写最裸的 Agent 循环。

它只做三件事：

1. 调模型；
2. 模型要工具就执行，并把结果作为 `ToolMessage` 喂回去；
3. 模型不要工具了就收敛，把最后那段文本当答案。

没有 LangGraph、没有 `create_react_agent`、没有检查点。ch05 的生产 Agent
（`app/agent/react.py`）就是这个循环加上流式、停止预算、错误处理和元工具；
保留这个脚本是为了让「重构前」有一个能跑的对照物。

用法：

    uv run python -m scripts.bare_agent_loop --fake
    uv run python -m scripts.bare_agent_loop --message "订单 1001 的状态"

`--fake` 零成本，用内联假模型演示「先查订单、再查商品、最后收敛」。
`--message` 打真上游，会花钱。脚本只绑 4 个内置工具（不含 MCP 工具）。
"""

import argparse
import asyncio
import sys
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.llm import get_chat_model
from app.tools import ALL_TOOLS, TOOLS_BY_NAME
from app.tools.runner import run_tool


@dataclass
class LoopResult:
    messages: list[BaseMessage]
    steps: int
    tool_calls: int
    final_text: str
    stopped: Literal["converged", "max_steps"]


def _message_text(message: AIMessage) -> str:
    """`AIMessage.text` 在新版 LangChain 上统一处理 content blocks。"""
    return message.text


async def run_loop(
    model, messages: list[BaseMessage], *, max_steps: int = 5
) -> LoopResult:
    """最裸的 ReAct：调模型 → 执行工具 → 回灌 → 直到没有工具调用。"""
    messages = list(messages)
    steps = 0
    tool_calls = 0

    while steps < max_steps:
        steps += 1
        ai = await model.bind_tools(ALL_TOOLS).ainvoke(messages)
        messages.append(ai)

        if not ai.tool_calls:
            return LoopResult(
                messages=messages,
                steps=steps,
                tool_calls=tool_calls,
                final_text=_message_text(ai),
                stopped="converged",
            )

        for call in ai.tool_calls:
            tool = TOOLS_BY_NAME.get(call["name"])
            if tool is None:
                # 裸循环不做花活：未知工具也回一句人话，让模型自己改口。
                messages.append(
                    ToolMessage(
                        f"没有名为 {call['name']} 的工具。",
                        tool_call_id=call["id"],
                    )
                )
                continue
            outcome = await run_tool(tool, call)
            tool_calls += 1
            messages.append(
                ToolMessage(outcome.content, tool_call_id=call["id"])
            )

    return LoopResult(
        messages=messages,
        steps=steps,
        tool_calls=tool_calls,
        final_text="",
        stopped="max_steps",
    )


class _FakeLoopModel:
    """`--fake` 用的确定性模型：订单 → 商品 → 答案。"""

    def __init__(self) -> None:
        self._script = [
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "query_order",
                        "args": {"order_id": "1001"},
                        "id": "fake-call-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "query_product",
                        "args": {"product_id": "P1"},
                        "id": "fake-call-2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage("订单 1001 已发货，商品信息也查到了。"),
        ]

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return self._script.pop(0)


def _print_result(result: LoopResult) -> None:
    names = [
        call["name"]
        for message in result.messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    path = " → ".join(
        f"第 {index} 步 {name}" for index, name in enumerate(names, start=1)
    )
    if path:
        print(path + " → 收敛" if result.stopped == "converged" else path + " → 达到最大步数")
    print(f"步数 {result.steps}，工具调用 {result.tool_calls} 次")
    if result.final_text:
        print(f"客服：{result.final_text}")


async def _run(args: argparse.Namespace) -> int:
    if args.fake or not args.message:
        model = _FakeLoopModel()
        messages: list[BaseMessage] = [HumanMessage("订单 1001 的状态")]
    else:
        model = get_chat_model()
        messages = [HumanMessage(args.message)]

    result = await run_loop(model, messages, max_steps=args.max_steps)
    _print_result(result)
    return 0


def main() -> int:
    # Windows 控制台默认 GBK；脚本里有中文与箭头符号，先切成 UTF-8。
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="最裸的 ReAct 循环演示")
    parser.add_argument("--fake", action="store_true", help="用内联假模型，零成本")
    parser.add_argument("--message", help="打真上游；会花钱")
    parser.add_argument("--max-steps", type=int, default=5)
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
