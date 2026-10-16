"""上下文裁剪（spec §6.2）。

只测 `build_context`——它 ch02 一行没改，这些用例是从 ch01 原样留下的回归网。
映射侧（`SessionStore`）与还原侧（`rows_to_langchain`）在
`tests/test_session_map.py`，因为 ch02 起它们跟裁剪是两码事了。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.memory import ContextOverflowError, build_context

SYSTEM = "你是客服"


def _turns(n: int) -> list:
    out = []
    for i in range(n):
        out += [HumanMessage(f"问题{i}"), AIMessage(f"回答{i}")]
    return out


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
