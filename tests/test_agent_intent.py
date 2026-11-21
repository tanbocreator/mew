"""意图识别、分流、尾轮修复与三个固定出口。"""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.nodes import Nodes
from app.agent.state import Intent
from app.config import settings
from app.prompts.customer_service import REFUSAL_REPLY
from app.prompts.intent import IntentClassification
from app.prompts.workflow import (
    CHITCHAT_REPLY,
    COMPLAINT_REPLY,
    RETRIEVAL_ERROR_REPLY,
)
from tests.agent_fakes import make_deps


def _nodes(**kwargs):
    events: list[dict] = []
    nodes = Nodes(make_deps(**kwargs), emit=events.append)
    return nodes, events


def _state(**overrides):
    state = {"turn_id": "turn-1", "user_message": "订单 1001 的物流到哪了"}
    state.update(overrides)
    return state


def _tool_call(message_id: str = "a1") -> AIMessage:
    return AIMessage(
        "",
        id=message_id,
        tool_calls=[
            {
                "name": "query_order",
                "args": {"order_id": "1001"},
                "id": "c1",
                "type": "tool_call",
            }
        ],
    )


@pytest.mark.asyncio
async def test_classify_intent_returns_structured_output():
    async def classify(question: str) -> IntentClassification:
        return IntentClassification(
            intent=Intent.LOGISTICS, confidence=0.88, reason="问物流"
        )

    nodes, events = _nodes(classify_intent=classify)

    update = await nodes.classify_intent(_state())

    assert update["intent"] == "物流"
    assert update["intent_confidence"] == 0.88
    assert update["intent_reason"] == "问物流"
    assert any(event["node"] == "classify_intent" for event in events)


@pytest.mark.asyncio
async def test_classify_intent_fail_open_on_exception():
    async def broken(question: str) -> IntentClassification:
        raise RuntimeError("上游挂了")

    nodes, _ = _nodes(classify_intent=broken)

    update = await nodes.classify_intent(_state())

    assert update["intent"] == "售后"
    assert update["intent_confidence"] == 0.0
    assert "fail-open" in update["intent_reason"]


@pytest.mark.asyncio
async def test_classify_intent_fail_open_on_timeout(monkeypatch):
    async def slow(question: str) -> IntentClassification:
        await asyncio.sleep(1)
        return IntentClassification(
            intent=Intent.ORDER, confidence=1.0, reason="太慢"
        )

    monkeypatch.setattr(settings, "intent_timeout_seconds", 0.01)
    nodes, _ = _nodes(classify_intent=slow)

    update = await nodes.classify_intent(_state())

    assert update["intent"] == "售后"
    assert "fail-open" in update["intent_reason"]


@pytest.mark.asyncio
async def test_route_sets_exit_and_skips_gate_for_non_knowledge():
    nodes, events = _nodes()

    update = await nodes.route_by_intent({"intent": "物流", "turn_id": "t"})

    assert update == {"exit_route": "business", "gate_status": "skipped"}
    assert events[0]["node"] == "route_by_intent"


@pytest.mark.asyncio
async def test_route_leaves_gate_status_unset_for_knowledge():
    nodes, _ = _nodes()

    update = await nodes.route_by_intent({"intent": "商品咨询", "turn_id": "t"})

    assert update == {"exit_route": "knowledge"}


@pytest.mark.asyncio
async def test_resolve_coreference_is_passthrough():
    nodes, _ = _nodes()
    history = [
        HumanMessage("上一轮", id="h1"),
        AIMessage("上一轮回答", id="a1"),
    ]
    current = HumanMessage("这轮", id="h2")

    update = await nodes.resolve_coreference(
        {
            "messages": [*history, current],
            "user_message": "这轮",
            "turn_id": "t",
        }
    )

    assert update["resolved_query"] == "这轮"
    assert "messages" not in update


@pytest.mark.asyncio
async def test_resolve_coreference_removes_dangling_tail():
    nodes, _ = _nodes()
    history = [
        HumanMessage("上一轮", id="h1"),
        _tool_call("a1"),
    ]
    current = HumanMessage("这轮", id="h2")

    update = await nodes.resolve_coreference(
        {
            "messages": [*history, current],
            "user_message": "这轮",
            "turn_id": "t",
        }
    )

    # 悬空 tool_call 连同它前面没有回答的 user 一起清掉，否则下一轮会出现
    # 连续两条 user。
    assert {message.id for message in update["messages"]} == {"a1", "h1"}


@pytest.mark.asyncio
async def test_complaint_reply_returns_two_actions_and_appends_ai_message():
    nodes, _ = _nodes()

    update = await nodes.complaint_reply({"turn_id": "t"})

    assert update["reply"] == COMPLAINT_REPLY
    assert [message.content for message in update["messages"]] == [COMPLAINT_REPLY]
    assert [item["id"] for item in update["actions"]] == [
        "transfer_human",
        "create_ticket",
    ]
    assert update["actions"][1]["ticket_type"] == "投诉"


@pytest.mark.asyncio
async def test_chitchat_reply_is_exact_and_appends_ai_message():
    nodes, _ = _nodes()

    update = await nodes.chitchat_reply({"turn_id": "t"})

    assert update["reply"] == CHITCHAT_REPLY
    assert update["messages"][0].content == CHITCHAT_REPLY
    assert "actions" not in update


@pytest.mark.asyncio
async def test_fallback_reply_weak_uses_refusal_text_and_appends_ai_message():
    nodes, _ = _nodes()

    update = await nodes.fallback_reply({"gate_status": "not_found", "turn_id": "t"})

    assert update["reply"] == REFUSAL_REPLY
    assert update["messages"][0].content == REFUSAL_REPLY


@pytest.mark.asyncio
async def test_fallback_reply_error_uses_retrieval_error_text_and_appends_ai_message():
    nodes, _ = _nodes()

    update = await nodes.fallback_reply({"gate_status": "error", "turn_id": "t"})

    assert update["reply"] == RETRIEVAL_ERROR_REPLY
    assert update["messages"][0].content == RETRIEVAL_ERROR_REPLY


@pytest.mark.asyncio
async def test_finalize_log_prunes_messages_beyond_limit(monkeypatch):
    monkeypatch.setattr(settings, "history_read_limit", 2)
    nodes, events = _nodes()
    messages = [
        HumanMessage("一", id="m1"),
        AIMessage("一答", id="m2"),
        HumanMessage("二", id="m3"),
        AIMessage("二答", id="m4"),
    ]

    update = await nodes.finalize_log(
        {
            "messages": messages,
            "turn_id": "t",
            "intent": "闲聊",
            "exit_route": "chitchat",
            "gate_status": "skipped",
        }
    )

    assert [message.id for message in update["messages"]] == ["m1", "m2"]
    assert update["reply"] == "二答"
    assert any(event["node"] == "finalize_log" for event in events)
