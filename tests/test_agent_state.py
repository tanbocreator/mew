"""ch05 状态与分流表：纯常量，不碰模型、不碰库。"""

from app.agent.state import (
    EXIT_BY_INTENT,
    ChatState,
    ExitRoute,
    Intent,
    exit_for_intent,
)


def test_exit_by_intent_covers_all_eight():
    assert set(EXIT_BY_INTENT) == {intent.value for intent in Intent}
    assert set(EXIT_BY_INTENT.values()) == {route.value for route in ExitRoute}


def test_mapping_matches_ch06_rules():
    assert EXIT_BY_INTENT["商品咨询"] == "knowledge"
    assert EXIT_BY_INTENT["退款退货"] == "refund"
    assert EXIT_BY_INTENT["物流"] == "business"
    assert EXIT_BY_INTENT["订单"] == "business"
    assert EXIT_BY_INTENT["售后"] == "refund"
    assert EXIT_BY_INTENT["投诉"] == "complaint"
    assert EXIT_BY_INTENT["闲聊"] == "chitchat"
    assert EXIT_BY_INTENT["其他"] == "business"


def test_unknown_intent_falls_back_to_business():
    assert exit_for_intent("不存在") == "business"
    assert exit_for_intent(None) == "business"


def test_intent_values_are_exact_chinese():
    assert [intent.value for intent in Intent] == [
        "物流",
        "订单",
        "商品咨询",
        "退款退货",
        "售后",
        "投诉",
        "闲聊",
        "其他",
    ]


def test_chat_state_declares_the_contract_keys():
    keys = set(ChatState.__annotations__)
    for key in (
        "messages",
        "turn_id",
        "session_id",
        "user_id",
        "conversation_id",
        "user_message",
        "resolved_query",
        "query_keywords",
        "order_id",
        "needs_order",
        "refund_order",
        "awaiting_slot",
        "pending_intent",
        "pending_query",
        "resume_refund",
        "selected_order_id",
        "intent",
        "exit_route",
        "candidates",
        "retrieval_error",
        "gate_status",
        "gate_reason",
        "evidence",
        "citations",
        "actions",
        "reply",
        "agent_steps",
        "agent_tool_calls",
        "approximate_tokens",
        "error",
        "history_ctx",
        "summary_upto_msg_id",
        "layer1_from_msg_id",
        "history_budget",
        "layer1_budget",
        "layer2_budget",
        "current_user_msg_id",
    ):
        assert key in keys
