"""resolve_coreference 普通路径：写入理解结果、清 pending、保留残轮修复。"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.nodes import Nodes
from app.agent.understanding import QueryUnderstanding
from tests.agent_fakes import make_deps


def _nodes(**kwargs):
    events: list[dict] = []
    nodes = Nodes(make_deps(**kwargs), emit=events.append)
    return nodes, events


def _state(**overrides):
    state = {"turn_id": "t", "user_message": "这个能退吗"}
    state.update(overrides)
    return state


@pytest.mark.asyncio
async def test_resolve_coreference_writes_understanding_fields():
    seen: dict = {}

    async def understand(question, history_ctx, *, selected_order_id=None):
        seen["history_ctx"] = history_ctx
        return QueryUnderstanding("订单 1001 能退吗", ["退货"], "1001", True)

    nodes, events = _nodes(understand_query=understand)
    ctx = {
        "summary": "第1段：用户报过订单 1001",
        "text": "用户：订单 1001 到哪了",
        "count": 1,
        "tokens": 10,
    }

    update = await nodes.resolve_coreference(
        _state(
            messages=[HumanMessage("这个能退吗", id="h1")],
            history_ctx=ctx,
        )
    )

    assert seen["history_ctx"] == ctx
    assert update["resolved_query"] == "订单 1001 能退吗"
    assert update["query_keywords"] == ["退货"]
    assert update["order_id"] == "1001" and update["needs_order"] is True
    assert update["resume_refund"] is False
    assert events[0]["resolved"] == "订单 1001 能退吗"
    assert events[0]["order_id"] == "1001"
    assert events[0]["needs_order"] is True


@pytest.mark.asyncio
async def test_normal_turn_clears_pending_fields():
    nodes, _ = _nodes()

    update = await nodes.resolve_coreference(
        _state(
            messages=[HumanMessage("我想问别的", id="h1")],
            user_message="我想问别的",
            awaiting_slot="order_id",
            pending_intent="退款退货",
            pending_query="我要退款",
            refund_order={"order_id": "SO1"},
            selected_order_id=None,
        )
    )

    assert update["awaiting_slot"] is None
    assert update["pending_intent"] is None
    assert update["pending_query"] is None
    assert update["refund_order"] is None
    assert update["resume_refund"] is False


@pytest.mark.asyncio
async def test_resolve_coreference_removes_dangling_tail():
    nodes, _ = _nodes()
    history = [
        HumanMessage("旧问题", id="h1"),
        AIMessage(
            "",
            id="a1",
            tool_calls=[
                {
                    "name": "query_order",
                    "args": {"order_id": "1001"},
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        ),
    ]

    update = await nodes.resolve_coreference(
        {
            "messages": [*history, HumanMessage("新问题", id="h2")],
            "user_message": "新问题",
            "turn_id": "t",
        }
    )

    assert {message.id for message in update["messages"]} == {"a1", "h1"}
