"""上下文预算：从模型窗口倒推（ch07 spec §6.2/§6.3）。

ch08 起按新工具集（4 内置 + 3 MCP + suggest_actions）与新 Prompt 重新
校准 reserve=2480，演示配置的数字随之变为 6264 / 4384 / 1879。
"""

import pytest

from app.config import settings
from app.context.budget import ContextBudget, ContextBudgetError, compute_budget


def _demo(monkeypatch):
    monkeypatch.setattr(settings, "model_context_window", 18000)
    monkeypatch.setattr(settings, "max_output_tokens", 2000)
    monkeypatch.setattr(settings, "max_user_input_tokens", 2000)
    monkeypatch.setattr(settings, "agent_max_steps", 3)
    monkeypatch.setattr(settings, "tool_result_max_tokens", 1200)
    monkeypatch.setattr(settings, "rerank_top_k", 5)


def test_demo_config_matches_acceptance(monkeypatch):
    _demo(monkeypatch)

    b = compute_budget()

    assert isinstance(b, ContextBudget)
    assert b.window_available == 6264
    assert (b.history_budget, b.layer1_budget, b.layer2_budget) == (
        6264,
        4384,
        1879,
    )


def test_demo_components(monkeypatch):
    _demo(monkeypatch)

    b = compute_budget()

    assert b.react_peak == 3600
    assert b.evidence_reserve == 1000
    assert b.system_reserve == 2480
    assert b.summary_reserve == 400
    assert b.safety_margin == 256


def test_insufficient_budget_raises(monkeypatch):
    monkeypatch.setattr(settings, "model_context_window", 100)

    with pytest.raises(ContextBudgetError, match="上下文预算不足"):
        compute_budget()


def test_summary_projection_raises_history_cost(monkeypatch):
    _demo(monkeypatch)
    base = compute_budget()

    longer = compute_budget(summary_text="梗" * 800)

    assert longer.summary_reserve == 800
    assert longer.history_budget == base.history_budget - 400


def test_effective_rerank_top_k_falls_back(monkeypatch):
    from app.context.budget import effective_rerank_top_k

    monkeypatch.setattr(settings, "rerank_top_k", 0)
    monkeypatch.setattr(settings, "rag_rerank_top_n", 10)
    assert effective_rerank_top_k() == 10

    monkeypatch.setattr(settings, "rerank_top_k", 5)
    assert effective_rerank_top_k() == 5


def test_static_prompt_estimate_is_below_default_reserve():
    from app.context.budget import estimate_static_prompt_tokens

    actual = estimate_static_prompt_tokens(3)

    assert actual > 0
    assert actual <= settings.context_system_reserve_tokens


def test_default_history_budget_uses_want_turns(monkeypatch):
    monkeypatch.setattr(settings, "model_context_window", 131072)
    monkeypatch.setattr(settings, "max_output_tokens", 2000)
    monkeypatch.setattr(settings, "max_user_input_tokens", 2000)
    monkeypatch.setattr(settings, "agent_max_steps", 5)
    monkeypatch.setattr(settings, "tool_result_max_tokens", 1200)
    monkeypatch.setattr(settings, "rerank_top_k", 0)
    monkeypatch.setattr(settings, "rag_rerank_top_n", 10)
    monkeypatch.setattr(settings, "context_keep_turns", 60)
    monkeypatch.setattr(settings, "context_turn_tokens", 1000)

    b = compute_budget()

    assert b.history_budget == 60000
    assert b.layer1_budget == 42000
