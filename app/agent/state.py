"""ch05 图状态与分流表。

**分流表是常量，不是模型输出。** 模型只负责七类意图；意图到四个出口的映射
写死在这里，任何「模型自己决定走哪条路」的改动都是对本章设计的推翻。

`ChatState.messages` 用 `add_messages` 而不是 `operator.add`：它给无 id 的
消息补 id、按 id 去重，并让 `RemoveMessage` 生效（finalize 瘦身与尾部半轮
修复都依赖它）。
"""

import uuid
from collections.abc import Sequence
from enum import Enum
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.graph.message import add_messages

from app.prompts.intent import Intent


class ExitRoute(str, Enum):
    """五个出口。知识类与退款类都会先检索再进 Agent。"""

    KNOWLEDGE = "knowledge"
    BUSINESS = "business"
    REFUND = "refund"
    COMPLAINT = "complaint"
    CHITCHAT = "chitchat"


# 用户 2026-11 明确给定的分流规则（ch06）：
#   商品咨询             → 知识类（强制预检索，不扩写）
#   退款退货 / 售后      → 退款确定性子流程（订单 + 扩写 + 强制政策检索）
#   物流 / 订单 / 其他   → 业务数据类（Agent 自己调工具 / 澄清）
#   投诉                 → 不进 Agent，固定安抚 + 双动作选项
#   闲聊                 → 不进 Agent，固定话术
EXIT_BY_INTENT: dict[str, str] = {
    Intent.PRODUCT.value: ExitRoute.KNOWLEDGE.value,
    Intent.REFUND.value: ExitRoute.REFUND.value,
    Intent.LOGISTICS.value: ExitRoute.BUSINESS.value,
    Intent.ORDER.value: ExitRoute.BUSINESS.value,
    Intent.AFTER_SALES.value: ExitRoute.REFUND.value,
    Intent.COMPLAINT.value: ExitRoute.COMPLAINT.value,
    Intent.CHITCHAT.value: ExitRoute.CHITCHAT.value,
    Intent.OTHER.value: ExitRoute.BUSINESS.value,
}


def exit_for_intent(intent: str | None) -> str:
    """未知意图/None 一律按业务数据类处理：Agent 能接手追问。

    ch06 起「售后」走 refund，兜底仍是 business；不要再按「售后」兜底，
    否则分类异常会把用户推进需要订单的退款子流程。
    """
    return EXIT_BY_INTENT.get(intent or "", ExitRoute.BUSINESS.value)


class ChatState(TypedDict, total=False):
    """整张图共享的状态。

    字段分三组：入口事实（turn/session/user/conversation/message）、会话
    （messages，检查点持久化）、节点产物（意图、证据、动作、步数）。节点只
    返回增量；不返回整份状态。
    """

    # 入口
    turn_id: str
    session_id: str
    user_id: str
    conversation_id: int
    user_message: str

    # 会话
    messages: Annotated[list[AnyMessage], add_messages]
    # ch07：路由依赖算好的上下文材料；早节点吃 history_ctx，Agent 吃锚点/预算。
    history_ctx: dict[str, Any]
    summary_upto_msg_id: int | None
    layer1_from_msg_id: int | None
    history_budget: int
    layer1_budget: int
    layer2_budget: int
    current_user_msg_id: int | None

    # 节点产物
    resolved_query: str
    # 以下四个来自 resolve_coreference 的指代消解结果；query_keywords 只用于
    # 检索侧，绝不写进索引。
    query_keywords: list[str]
    order_id: str | None
    needs_order: bool
    # 退款子流程 / 槽位续跑
    refund_order: dict[str, Any] | None
    awaiting_slot: str | None
    pending_intent: str | None
    pending_query: str | None
    resume_refund: bool
    selected_order_id: str | None
    # ch08 写操作确认流与工具清单快照（全部纯 dict，可进检查点）
    pending_write: dict[str, Any] | None
    agent_continuation: bool
    resume_decision: str | None
    tool_snapshot: list[dict[str, Any]]
    intent: str
    intent_confidence: float
    intent_reason: str
    exit_route: str
    candidates: list[dict[str, Any]]
    # ch09：当轮召回片段快照（原文+得分），👎 回捞用；每轮入口清空。
    retrieval_snapshot: list[dict[str, Any]] | None
    retrieval_error: str | None
    gate_status: str | None
    gate_reason: str | None
    evidence: str | None
    citations: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    reply: str | None
    agent_steps: int
    agent_tool_calls: int
    approximate_tokens: int
    error: str | None


def ensure_message_id(message: BaseMessage) -> str:
    """检查点/RemoveMessage 都需要 id；没有就补一个并返回。"""
    if not message.id:
        message.id = uuid.uuid4().hex
    return message.id


def sanitize_messages(
    messages: Sequence[BaseMessage],
) -> tuple[list[BaseMessage], list[str]]:
    """清掉尾部不完整的轮次，返回 (保留列表, 被删消息 id 列表)。

    只动尾部，不重排中间。三种残缺：

    - 尾部只有 user、没有回答；
    - 尾部是 `AIMessage(tool_calls)`，没有对应 `ToolMessage`；
    - 尾部是工具组但没有最终 assistant 回答（进程死在工具执行后）。

    工具组从拥有它的 `AIMessage(tool_calls)` 整段删除——只删一半会留下
    悬空 tool_call，下一轮喂上游就是协议违规。
    """
    kept = list(messages)
    removed: list[str] = []

    while kept:
        last = kept[-1]

        if isinstance(last, HumanMessage):
            removed.append(ensure_message_id(kept.pop()))
            continue

        if isinstance(last, AIMessage) and last.tool_calls:
            removed.append(ensure_message_id(kept.pop()))
            continue

        if isinstance(last, ToolMessage):
            owner: int | None = None
            for index in range(len(kept) - 1, -1, -1):
                message = kept[index]
                if isinstance(message, HumanMessage):
                    break
                if isinstance(message, AIMessage) and message.tool_calls:
                    owner = index
                    break

            if owner is None:
                removed.append(ensure_message_id(kept.pop()))
                continue

            for message in kept[owner:]:
                removed.append(ensure_message_id(message))
            del kept[owner:]
            continue

        break

    return kept, removed
