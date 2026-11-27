"""退款确定性子流程：订单获取、槽位等待、政策检索与续跑。"""

import asyncio

import pytest
from langchain_core.messages import HumanMessage

from app.agent.nodes import Nodes
from app.agent.understanding import QueryUnderstanding
from app.config import settings
from app.prompts.refund import (
    NO_ORDER_REPLY,
    ORDER_SELECT_REPLY,
    REFUND_REASONS,
    format_order_facts,
)
from app.rag.retrieval import RetrievedChunk
from app.tools.order import list_orders_for_user
from tests.agent_fakes import make_deps


def _nodes(**kwargs):
    events: list[dict] = []
    nodes = Nodes(make_deps(**kwargs), emit=events.append)
    return nodes, events


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        score=0.9,
        rerank_score=0.8,
        category="退货政策",
        questions="退货条件",
        answer="签收 7 天内可无理由退货。",
        section_path="退货政策 > 七天无理由",
        content_type="policy",
        is_key_clause=True,
    )


@pytest.mark.asyncio
async def test_acquire_order_uses_selected_order_id():
    user_id = "visitor-1"
    expected = list_orders_for_user(user_id)[0]["order_id"]
    nodes, _ = _nodes()

    update = await nodes.acquire_order(
        {
            "turn_id": "t",
            "user_id": user_id,
            "selected_order_id": expected,
            "needs_order": True,
            "order_id": None,
            "intent": "退款退货",
        }
    )

    assert update["refund_order"]["order_id"] == expected
    assert update["awaiting_slot"] is None


@pytest.mark.asyncio
async def test_acquire_order_uses_understood_order_id():
    nodes, _ = _nodes()

    update = await nodes.acquire_order(
        {
            "turn_id": "t",
            "user_id": "visitor-1",
            "selected_order_id": None,
            "needs_order": True,
            "order_id": "1001",
            "intent": "退款退货",
        }
    )

    assert update["refund_order"]["order_id"] == "1001"
    assert update["awaiting_slot"] is None


@pytest.mark.asyncio
async def test_acquire_order_waits_when_order_needed():
    nodes, events = _nodes()

    update = await nodes.acquire_order(
        {
            "turn_id": "t",
            "user_id": "visitor-1",
            "selected_order_id": None,
            "needs_order": True,
            "order_id": None,
            "intent": "退款退货",
            "resolved_query": "我要退款",
        }
    )

    assert update["awaiting_slot"] == "order_id"
    assert update["pending_intent"] == "退款退货"
    assert update["pending_query"] == "我要退款"
    assert update["refund_order"] is None
    assert events[0] == {"type": "token", "text": ORDER_SELECT_REPLY}
    select = [event for event in events if event["type"] == "order_select"][0]
    assert len(select["items"]) == 3
    assert select["intent"] == "退款退货"


@pytest.mark.asyncio
async def test_acquire_order_generic_policy_skips_selector():
    nodes, events = _nodes()

    update = await nodes.acquire_order(
        {
            "turn_id": "t",
            "user_id": "visitor-1",
            "selected_order_id": None,
            "needs_order": False,
            "order_id": None,
            "intent": "退款退货",
            "resolved_query": "退货政策是什么",
        }
    )

    assert update == {"refund_order": None}
    assert not [event for event in events if event["type"] == "order_select"]


@pytest.mark.asyncio
async def test_acquire_order_invalid_selected_waits_again():
    nodes, events = _nodes()

    update = await nodes.acquire_order(
        {
            "turn_id": "t",
            "user_id": "visitor-1",
            "selected_order_id": "NOT-AN-ORDER",
            "needs_order": True,
            "order_id": None,
            "intent": "退款退货",
            "resolved_query": "我要退款",
        }
    )

    assert update["awaiting_slot"] == "order_id"
    assert [event for event in events if event["type"] == "order_select"]


@pytest.mark.asyncio
async def test_acquire_order_no_orders_emits_transfer_action(monkeypatch):
    monkeypatch.setattr(
        "app.agent.nodes.list_orders_for_user", lambda *args, **kwargs: []
    )
    nodes, events = _nodes()

    update = await nodes.acquire_order(
        {
            "turn_id": "t",
            "user_id": "visitor-1",
            "selected_order_id": None,
            "needs_order": True,
            "order_id": None,
            "intent": "退款退货",
        }
    )

    assert update["reply"] == NO_ORDER_REPLY
    assert [event for event in events if event["type"] == "actions"]
    assert "awaiting_slot" not in update


@pytest.mark.asyncio
async def test_retrieve_policy_uses_expanded_queries():
    calls = []

    async def expand(question, order):
        return ["订单 1001 能退吗", "退货 7 天", "退货 运费"]

    async def retrieve_multi(queries, plan):
        calls.append((list(queries), plan))
        return [_chunk()]

    nodes, _ = _nodes(expand_queries=expand, retrieve_multi=retrieve_multi)

    update = await nodes.retrieve_policy(
        {
            "turn_id": "t",
            "resolved_query": "订单 1001 能退吗",
            "refund_order": {"order_id": "1001"},
            "query_keywords": ["退货"],
        }
    )

    assert update["candidates"] and update["retrieval_error"] is None
    assert len(calls[0][0]) == 3
    assert calls[0][1].canonical == "订单 1001 能退吗"
    assert calls[0][1].keywords == ["退货"]


@pytest.mark.asyncio
async def test_retrieve_policy_expand_failure_still_retrieves():
    async def expand(question, order):
        raise RuntimeError("扩写挂了")

    async def retrieve_multi(queries, plan):
        return [_chunk()]

    nodes, _ = _nodes(expand_queries=expand, retrieve_multi=retrieve_multi)

    update = await nodes.retrieve_policy(
        {
            "turn_id": "t",
            "resolved_query": "退货政策是什么",
            "refund_order": None,
            "query_keywords": [],
        }
    )

    assert update["retrieval_error"] is None
    assert update["candidates"]


@pytest.mark.asyncio
async def test_retrieve_policy_timeout_sets_error(monkeypatch):
    async def expand(question, order):
        return [question]

    async def retrieve_multi(queries, plan):
        await asyncio.sleep(1)
        return []

    monkeypatch.setattr(settings, "refund_retrieval_timeout_seconds", 0.01)
    nodes, _ = _nodes(expand_queries=expand, retrieve_multi=retrieve_multi)

    update = await nodes.retrieve_policy(
        {
            "turn_id": "t",
            "resolved_query": "退货政策是什么",
            "refund_order": None,
            "query_keywords": [],
        }
    )

    assert update["candidates"] == []
    assert "Timeout" in update["retrieval_error"]


@pytest.mark.asyncio
async def test_resolve_coreference_resume_uses_pending_and_hint():
    seen = {}

    async def understand(question, history, *, selected_order_id=None):
        seen["question"] = question
        seen["hint"] = selected_order_id
        return QueryUnderstanding(
            f"订单 {selected_order_id} 能退吗",
            [],
            selected_order_id,
            True,
        )

    nodes, _ = _nodes(understand_query=understand)

    update = await nodes.resolve_coreference(
        {
            "messages": [
                HumanMessage("我选择订单 SO1，继续申请退款", id="h2")
            ],
            "user_message": "我选择订单 SO1，继续申请退款",
            "turn_id": "t",
            "awaiting_slot": "order_id",
            "pending_intent": "退款退货",
            "pending_query": "这个能退吗",
            "selected_order_id": "SO1",
        }
    )

    assert seen["question"] == "这个能退吗"
    assert seen["hint"] == "SO1"
    assert update["resume_refund"] is True
    assert update["intent"] == "退款退货"
    assert update["exit_route"] == "refund"
    assert update["order_id"] == "SO1" and update["needs_order"] is True


@pytest.mark.asyncio
async def test_resume_without_pending_falls_back_to_normal():
    nodes, _ = _nodes()

    update = await nodes.resolve_coreference(
        {
            "messages": [HumanMessage("我选择订单 SO1", id="h2")],
            "user_message": "我选择订单 SO1",
            "turn_id": "t",
            "awaiting_slot": "order_id",
            "selected_order_id": "SO1",
            # 没有 pending_intent / pending_query
        }
    )

    assert update["resume_refund"] is False
    assert update["resolved_query"] == "我选择订单 SO1"


@pytest.mark.asyncio
async def test_offer_refund_emits_form_for_refund_with_order():
    nodes, events = _nodes()

    update = await nodes.offer_refund(
        {
            "turn_id": "t",
            "intent": "退款退货",
            "refund_order": {"order_id": "SO1"},
            "gate_status": "ok",
        }
    )

    assert update == {}
    form = [event for event in events if event["type"] == "refund_form"][0]
    assert form["order_id"] == "SO1"
    assert form["reasons"] == list(REFUND_REASONS)


@pytest.mark.asyncio
async def test_offer_refund_skips_for_after_sales_or_missing_order():
    nodes, events = _nodes()

    await nodes.offer_refund(
        {"turn_id": "t", "intent": "售后", "refund_order": {"order_id": "SO1"}}
    )
    await nodes.offer_refund(
        {"turn_id": "t", "intent": "退款退货", "refund_order": None}
    )

    assert not [event for event in events if event["type"] == "refund_form"]


def test_format_order_facts_marks_missing_signed_at():
    text = format_order_facts(
        {
            "order_id": "1001",
            "product": "驱虫滴剂 中型犬",
            "status": "已发货",
            "signed_at": None,
        }
    )

    assert "订单号：1001" in text
    assert "状态：已发货" in text
    assert "签收时间：无" in text
