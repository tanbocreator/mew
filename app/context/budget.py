"""从模型窗口倒推上下文预算（ch07 spec §6.2）。

预算不是在配置里写死一个「历史 token 数」，而是：

    fixed = 输出预留 + 用户输入上限 + ReAct 瞬时峰值 + 静态 system/工具
            + 检索证据 + 注入梗概 + 安全余量
    window_available = 模型窗口 − fixed
    history_budget = min(想留住的轮数 × 每轮稳态占用, window_available)
    layer1 = int(history × 0.7), layer2 = int(history × 0.3)

演示配置（18000 / 2000 / 2000 / 3 / 1200 / 5）在 ch08 重新校准后的预留
（2480）下得到 6264 / 4384 / 1879，这组数字在 `tests/test_context_budget.py`
钉死。
"""

from dataclasses import dataclass

from app.config import settings
from app.context.tokens import estimate_text_tokens


class ContextBudgetError(Exception):
    """固定开销已把窗口吃光，历史预算无法为正。

    启动时打 error、请求期返 400；不能静默退化成「没有历史」继续跑，
    那样模型会拿一句缺头少尾的对话回答，用户和运维都看不出配置错了。
    """


@dataclass(frozen=True)
class ContextBudget:
    """一次预算计算的完整分解，日志与测试都看这份。"""

    model_window: int
    output_reserve: int
    user_input_reserve: int
    react_peak: int
    system_reserve: int
    evidence_reserve: int
    summary_reserve: int
    safety_margin: int
    window_available: int
    history_budget: int
    layer1_budget: int
    layer2_budget: int


def effective_rerank_top_k() -> int:
    """`RERANK_TOP_K > 0` 时覆盖 `RAG_RERANK_TOP_N`（检索与预算共用）。"""
    return settings.rerank_top_k or settings.rag_rerank_top_n


def compute_budget(summary_text: str = "") -> ContextBudget:
    """按当前 settings 计算预算；装不下历史时抛 `ContextBudgetError`。

    `summary_text` 是 `conversations.summary` 投影原文；投影越长，
    注入梗概的固定开销越大，历史预算被挤得越小。启动自检传空串。
    """
    react_peak = settings.agent_max_steps * settings.tool_result_max_tokens
    evidence_reserve = (
        effective_rerank_top_k() * settings.context_evidence_tokens_per_chunk
    )
    summary_reserve = max(
        settings.context_summary_reserve_tokens,
        estimate_text_tokens(summary_text),
    )
    fixed = (
        settings.max_output_tokens
        + settings.max_user_input_tokens
        + react_peak
        + settings.context_system_reserve_tokens
        + evidence_reserve
        + summary_reserve
        + settings.context_safety_margin_tokens
    )
    window_available = settings.model_context_window - fixed
    history_budget = min(
        settings.context_keep_turns * settings.context_turn_tokens,
        window_available,
    )
    layer1_budget = int(history_budget * 0.7)
    layer2_budget = int(history_budget * 0.3)

    budget = ContextBudget(
        model_window=settings.model_context_window,
        output_reserve=settings.max_output_tokens,
        user_input_reserve=settings.max_user_input_tokens,
        react_peak=react_peak,
        system_reserve=settings.context_system_reserve_tokens,
        evidence_reserve=evidence_reserve,
        summary_reserve=summary_reserve,
        safety_margin=settings.context_safety_margin_tokens,
        window_available=window_available,
        history_budget=history_budget,
        layer1_budget=layer1_budget,
        layer2_budget=layer2_budget,
    )
    if window_available <= 0 or history_budget <= 0 or layer1_budget <= 0:
        raise ContextBudgetError(
            "上下文预算不足：" + format_budget_breakdown(budget)
        )
    return budget


def estimate_static_prompt_tokens(max_steps: int) -> int:
    """估算静态 System + 工具定义的 token，供启动自检对比预留。

    ch08 起按当前 catalog（内置 + 已发现的 MCP 工具 + suggest_actions）算；
    改 Prompt / 工具 schema 都要重跑本函数与预算测试。
    """
    import json

    from langchain_core.utils.function_calling import convert_to_openai_tool

    from app.agent.tools import agent_tools_for
    from app.context.assembly import build_static_system

    total = estimate_text_tokens(build_static_system(max_steps).content)
    for tool in agent_tools_for(None):
        total += estimate_text_tokens(
            json.dumps(convert_to_openai_tool(tool), ensure_ascii=False)
        )
    return total


def format_budget_breakdown(budget: ContextBudget) -> str:
    """一行可 grep 的分解；启动日志与 400 文案共用。"""
    return (
        f"window={budget.model_window} output={budget.output_reserve} "
        f"user_input={budget.user_input_reserve} react_peak={budget.react_peak} "
        f"system={budget.system_reserve} evidence={budget.evidence_reserve} "
        f"summary={budget.summary_reserve} safety={budget.safety_margin} "
        f"window_available={budget.window_available} "
        f"history={budget.history_budget} layer1={budget.layer1_budget} "
        f"layer2={budget.layer2_budget}"
    )
