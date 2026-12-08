"""调模型前的上下文装配（ch07 spec §9）。

固定顺序：

    System（静态人设 + 红线 + 工具工作方式）
    → 层 2 截短消息 → 层 1 原文 → 当前 user
    → 一条合并的 HumanMessage（早期梗概 + 证据 + 订单事实 + 退款规则）

合并消息**绝不能是 SystemMessage**：上游模板会把所有 system 上提合并，
工具定义被挤到可变内容之后，前缀缓存整段作废。它只挂在当前 user 之后。
"""

from dataclasses import dataclass
from collections.abc import Sequence

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from app.context.layers import shorten_layer2, split_layers, split_turn_groups
from app.context.tokens import estimate_messages_tokens
from app.prompts.customer_service import render_system_message
from app.prompts.refund import REFUND_ADDENDUM, format_order_facts
from app.prompts.workflow import AGENT_ADDENDUM


@dataclass(frozen=True)
class AgentContext:
    """Agent 本轮实际发出去的消息列表与估算。"""

    messages: list[BaseMessage]
    window_count: int
    tokens: int
    hard_trimmed: bool


def build_static_system(max_steps: int) -> SystemMessage:
    """静态 system：每轮逐字一致，不含证据/订单/退款等变量。"""
    text = (
        render_system_message().content
        + "\n\n"
        + AGENT_ADDENDUM.format(max_steps=max_steps)
    )
    return SystemMessage(content=text)


def build_dynamic_message(
    *,
    summary: str,
    evidence: str | None,
    order: dict | None,
    refund: bool,
) -> HumanMessage | None:
    """摘要 + 证据 + 订单事实 + 退款规则合成一条；全空返回 None。"""
    parts = ["（以下是系统补充信息，不是用户新说的话）"]
    if summary and summary.strip():
        parts.append("# 早期对话梗概\n" + summary.strip())
    if evidence:
        parts.append("# 本轮知识库检索结果\n" + evidence)
    if order:
        parts.append(
            "# 本轮订单信息（系统查询结果，权威数据，不要改写）\n"
            + format_order_facts(order)
        )
    if refund:
        parts.append(REFUND_ADDENDUM)
    if len(parts) == 1:
        return None
    return HumanMessage(content="\n\n".join(parts))


def build_agent_context(
    *,
    static_system: SystemMessage,
    history: Sequence[BaseMessage],
    current_user: BaseMessage,
    summary_upto_msg_id: int | None,
    layer1_from_msg_id: int | None,
    summary_text: str,
    evidence: str | None,
    order: dict | None,
    refund: bool,
    assistant_prefix_chars: int,
    model_window: int,
    max_output_tokens: int,
) -> AgentContext:
    """按锚点切层、截短、追加合并消息；超窗口时丢最老层 1 完整组。"""
    layer1_raw, layer2_raw = split_layers(
        history,
        summary_upto_msg_id=summary_upto_msg_id,
        layer1_from_msg_id=layer1_from_msg_id,
    )
    layer2_short = shorten_layer2(
        layer2_raw, assistant_prefix_chars=assistant_prefix_chars
    )
    dynamic = build_dynamic_message(
        summary=summary_text,
        evidence=evidence,
        order=order,
        refund=refund,
    )

    def assemble(layer1: Sequence[BaseMessage]) -> list[BaseMessage]:
        messages: list[BaseMessage] = [
            static_system,
            *layer2_short,
            *layer1,
            current_user,
        ]
        if dynamic is not None:
            messages.append(dynamic)
        return messages

    messages = assemble(layer1_raw)
    hard_trimmed = False
    if (
        layer1_raw
        and estimate_messages_tokens(messages) + max_output_tokens > model_window
    ):
        groups = split_turn_groups(layer1_raw)
        while groups:
            candidate = [m for g in groups for m in g.messages]
            candidate_messages = assemble(candidate)
            if (
                estimate_messages_tokens(candidate_messages)
                + max_output_tokens
                <= model_window
            ):
                break
            groups.pop(0)
            hard_trimmed = True
        messages = assemble([m for g in groups for m in g.messages])

    return AgentContext(
        messages=messages,
        window_count=len(messages),
        tokens=estimate_messages_tokens(messages),
        hard_trimmed=hard_trimmed,
    )
