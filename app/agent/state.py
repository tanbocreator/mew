"""ch05 图状态与分流表。

**分流表是常量，不是模型输出。** 模型只负责七类意图；意图到四个出口的映射
写死在这里，任何「模型自己决定走哪条路」的改动都是对本章设计的推翻。

`ChatState.messages` 用 `add_messages` 而不是 `operator.add`：它给无 id 的
消息补 id、按 id 去重，并让 `RemoveMessage` 生效（finalize 瘦身与尾部半轮
修复都依赖它）。
"""

from enum import Enum
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Intent(str, Enum):
    """七类意图。值就是送给模型/日志的字面量，成员名只服务 Python。"""

    LOGISTICS = "物流"
    ORDER = "订单"
    PRODUCT = "商品咨询"
    REFUND = "退款退货"
    AFTER_SALES = "售后"
    COMPLAINT = "投诉"
    CHITCHAT = "闲聊"


class ExitRoute(str, Enum):
    """四个出口。知识类是唯一会先检索再进 Agent 的出口。"""

    KNOWLEDGE = "knowledge"
    BUSINESS = "business"
    COMPLAINT = "complaint"
    CHITCHAT = "chitchat"


# 用户 2026-11 明确给定的分流规则：
#   商品咨询 / 退款退货 → 知识类（强制预检索）
#   物流 / 订单 / 售后   → 业务数据类（Agent 自己调工具）
#   投诉                 → 不进 Agent，固定安抚 + 双动作选项
#   闲聊                 → 不进 Agent，固定话术
EXIT_BY_INTENT: dict[str, str] = {
    Intent.PRODUCT.value: ExitRoute.KNOWLEDGE.value,
    Intent.REFUND.value: ExitRoute.KNOWLEDGE.value,
    Intent.LOGISTICS.value: ExitRoute.BUSINESS.value,
    Intent.ORDER.value: ExitRoute.BUSINESS.value,
    Intent.AFTER_SALES.value: ExitRoute.BUSINESS.value,
    Intent.COMPLAINT.value: ExitRoute.COMPLAINT.value,
    Intent.CHITCHAT.value: ExitRoute.CHITCHAT.value,
}


def exit_for_intent(intent: str | None) -> str:
    """未知意图/None 一律按售后处理：业务数据类，Agent 能接手追问。"""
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

    # 节点产物
    resolved_query: str
    intent: str
    intent_confidence: float
    intent_reason: str
    exit_route: str
    candidates: list[dict[str, Any]]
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
