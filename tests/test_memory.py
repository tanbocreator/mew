"""上下文裁剪（spec §6.2）。

只测 `build_context`——它 ch02 一行没改，这些用例是从 ch01 原样留下的回归网。
映射侧（`SessionStore`）与还原侧（`rows_to_langchain`）在
`tests/test_session_map.py`，因为 ch02 起它们跟裁剪是两码事了。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.memory import ContextOverflowError, _complete_turns, build_context

SYSTEM = "你是客服"


def _turns(n: int) -> list:
    out = []
    for i in range(n):
        out += [HumanMessage(f"问题{i}"), AIMessage(f"回答{i}")]
    return out


def _tool_turn() -> list:
    """ch02 的一轮工具对话：H → A(tool_calls) → Tool → A。"""
    return [
        HumanMessage("我的订单到哪了"),
        AIMessage(
            "",
            tool_calls=[
                {
                    "name": "query_logistics",
                    "args": {"order_id": "1001"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage("SF123 已签收", tool_call_id="call_1"),
        AIMessage("已签收。"),
    ]


class TestBuildContext:
    def test_includes_system_and_new_user_message(self):
        ctx = build_context(
            [], "你好", system_prompt=SYSTEM, budget=1000, min_keep_turns=2
        )
        assert ctx[0] == SystemMessage(SYSTEM)
        assert ctx[-1] == HumanMessage("你好")

    def test_keeps_min_turns_even_over_budget(self):
        """规则 4：轮次下限优先于 token 上限。"""
        ctx = build_context(
            _turns(10), "新问题", system_prompt=SYSTEM, budget=1, min_keep_turns=2
        )
        # 至少 System + 最近 2 轮（4 条）+ 本轮 user
        assert len(ctx) >= 1 + 4 + 1
        assert ctx[-1] == HumanMessage("新问题")

    def test_never_starts_with_orphan_assistant(self):
        ctx = build_context(
            _turns(5), "新问题", system_prompt=SYSTEM, budget=60, min_keep_turns=1
        )
        assert ctx[1].type == "human"

    def test_trims_within_budget_when_possible(self):
        ctx = build_context(
            _turns(1), "新问题", system_prompt=SYSTEM, budget=10000, min_keep_turns=1
        )
        assert [m.content for m in ctx] == ["你是客服", "问题0", "回答0", "新问题"]

    def test_keeps_tool_turns_under_a_tight_budget(self):
        """ch02：最近一轮是工具轮时，轮次下限仍然要生效。

        `_last_complete_turns` 原来只认相邻的 (H, A)，而工具轮的真实形状是
        `H → A(tool_calls) → Tool → A`——从尾部第一步就对不上，floor 恒为空。
        预算紧张时本该保底的最近两轮会被静默丢掉，甚至把整条消息判成超预算。
        """
        history = _turns(1) + _tool_turn()
        ctx = build_context(
            history, "新问题", system_prompt=SYSTEM, budget=1, min_keep_turns=2
        )
        assert ctx[1:-1] == history  # 两轮下限：普通轮 + 工具轮
        assert ctx[-1] == HumanMessage("新问题")

    def test_tool_call_message_is_not_a_complete_reply(self):
        """只有 tool_calls、没有最终回答的 AIMessage 不算"答过"。

        把它算进去，一个断在工具执行后的半轮会顶一个完整轮次，
        规则 5（连下限都放不下就报错）于是漏判。
        """
        assert _complete_turns(_tool_turn()[:3]) == 0
        assert _complete_turns(_tool_turn()) == 1

    def test_raises_on_impossible_budget(self):
        """规则 5：连下限都塞不进去 → 报错，不静默截断。"""
        with pytest.raises(ContextOverflowError) as exc:
            build_context(
                [],
                "长" * 5000,
                system_prompt=SYSTEM,
                budget=10,
                min_keep_turns=2,
            )
        msg = str(exc.value)
        assert "10" in msg  # 预算
        assert "5000" in msg or str(len(msg))  # 实际估算
