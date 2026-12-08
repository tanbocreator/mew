"""整张图的集成：四出口、证据闸、检查点累积与尾轮修复。"""

from dataclasses import asdict

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph
from app.agent.nodes import Nodes
from app.agent.state import Intent
from app.agent.understanding import QueryUnderstanding
from app.prompts.intent import IntentClassification
from app.prompts.workflow import CHITCHAT_REPLY, COMPLAINT_REPLY
from app.rag.gate import EvidenceDecision
from app.rag.retrieval import RetrievedChunk
from app.tools.order import list_orders_for_user
from tests.agent_fakes import (
    ScriptedChatModel,
    make_deps,
    text_chunks,
)


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        score=0.9,
        rerank_score=0.8,
        category="配送与运费",
        questions="邮费是多少",
        answer="满 99 包邮",
        section_path="配送与运费 > 邮费",
        content_type="faq",
        is_key_clause=False,
    )


def _input(message: str, message_id: str = "h1") -> dict:
    return {
        "messages": [HumanMessage(message, id=message_id)],
        "user_message": message,
        "turn_id": f"turn-{message_id}",
        "session_id": "s1",
        "user_id": "u1",
        "conversation_id": 1,
    }


async def _collect(graph, input_state: dict, thread: str = "t1"):
    config = {"configurable": {"thread_id": thread}}
    chunks = [
        chunk
        async for chunk in graph.astream(
            input_state,
            config,
            stream_mode=["custom", "updates"],
            version="v2",
        )
    ]
    final = await graph.aget_state(config)
    return chunks, final


def _stages(chunks) -> list[str]:
    return [
        chunk["data"]["node"]
        for chunk in chunks
        if chunk.get("type") == "custom"
        and chunk["data"].get("type") == "stage"
    ]


@pytest.mark.asyncio
async def test_knowledge_route_visits_retrieve_and_gate_then_agent():
    model = ScriptedChatModel([text_chunks("满 99 包邮")])

    async def retrieve(question: str, plan):
        return [_chunk()]

    async def assess(question: str, hits, *, context=None):
        return EvidenceDecision(status="ok", reason="够", hits=[_chunk()])

    graph = build_graph(
        make_deps(
            model=model,
            retrieve=retrieve,
            assess=assess,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.PRODUCT),
        ),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("退货政策是什么"))
    stages = _stages(chunks)

    assert stages == [
        "resolve_coreference",
        "classify_intent",
        "route_by_intent",
        "retrieve_knowledge",
        "confidence_gate",
        "agent",
        "finalize_log",
    ]
    assert final.values["gate_status"] == "ok"
    assert final.values["evidence"]
    assert final.values["reply"] == "满 99 包邮"
    system = model.received[0][0]
    assert isinstance(system, SystemMessage)
    assert "满 99 包邮" not in system.content
    assert "满 99 包邮" in model.received[0][-1].content


@pytest.mark.asyncio
async def test_weak_evidence_routes_to_fallback_without_agent():
    model = ScriptedChatModel([])  # 被调用就 AssertionError

    async def assess(question: str, hits, *, context=None):
        return EvidenceDecision(
            status="refused", reason="不够", hits=[_chunk()], source="self_check"
        )

    recorded: list[dict] = []

    async def record(**kwargs) -> bool:
        recorded.append(kwargs)
        return True

    graph = build_graph(
        make_deps(
            model=model,
            retrieve=lambda q, plan: _hits(),
            assess=assess,
            record_low_confidence=record,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.PRODUCT),
        ),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("这个型号支持快充吗"))

    assert final.values["gate_status"] == "refused"
    assert final.values["reply"]
    assert "agent" not in _stages(chunks)
    assert recorded[0]["source"] == "self_check"


@pytest.mark.asyncio
async def test_business_route_skips_retrieval():
    model = ScriptedChatModel([text_chunks("物流运输中")])

    async def retrieve(question: str, plan):
        raise AssertionError("业务数据类不应预检索")

    graph = build_graph(
        make_deps(
            model=model,
            retrieve=retrieve,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.LOGISTICS),
        ),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("订单 1001 的物流到哪了"))

    assert final.values["gate_status"] == "skipped"
    assert final.values["reply"] == "物流运输中"
    assert "retrieve_knowledge" not in _stages(chunks)
    assert "agent" in _stages(chunks)


@pytest.mark.asyncio
async def test_complaint_route_returns_two_actions_without_model():
    model = ScriptedChatModel([])

    graph = build_graph(
        make_deps(
            model=model,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.COMPLAINT),
        ),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("我要投诉"))

    assert final.values["reply"] == COMPLAINT_REPLY
    assert [item["id"] for item in final.values["actions"]] == [
        "transfer_human",
        "create_ticket",
    ]
    assert "agent" not in _stages(chunks)


@pytest.mark.asyncio
async def test_chitchat_route_returns_fixed_reply_without_model():
    model = ScriptedChatModel([])

    graph = build_graph(
        make_deps(
            model=model,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.CHITCHAT),
        ),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("今天天气怎么样"))

    assert final.values["reply"] == CHITCHAT_REPLY
    assert "agent" not in _stages(chunks)
    assert "retrieve_knowledge" not in _stages(chunks)


@pytest.mark.asyncio
async def test_unknown_intent_fail_open_routes_business():
    model = ScriptedChatModel([text_chunks("我帮您看看")])

    async def broken(question: str, history_ctx=None):
        raise RuntimeError("分类器挂了")

    graph = build_graph(
        make_deps(model=model, classify_intent=broken),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("那它呢"))

    assert final.values["intent"] == "其他"
    assert final.values["exit_route"] == "business"
    assert "agent" in _stages(chunks)


@pytest.mark.asyncio
async def test_checkpoint_accumulates_two_turns():
    model = ScriptedChatModel([])
    graph = build_graph(
        make_deps(model=model, classify_intent=lambda q, history_ctx=None: _intent(Intent.CHITCHAT)),
        InMemorySaver(),
    )

    await _collect(graph, _input("你好", "h1"), thread="same")
    _, final = await _collect(graph, _input("今天天气", "h2"), thread="same")

    contents = [message.content for message in final.values["messages"]]
    assert contents == [
        "你好",
        CHITCHAT_REPLY,
        "今天天气",
        CHITCHAT_REPLY,
    ]


@pytest.mark.asyncio
async def test_finalize_log_keeps_full_checkpoint():
    """ch07：State 保留完整历史，finalize_log 不再 RemoveMessage 瘦身。"""
    nodes = Nodes(make_deps())
    messages = [HumanMessage(f"m{i}", id=f"m{i}") for i in range(50)]

    update = await nodes.finalize_log({"messages": messages, "reply": "答"})

    assert update == {"reply": "答"}


@pytest.mark.asyncio
async def test_dangling_tail_is_removed_before_agent():
    model = ScriptedChatModel([text_chunks("新回答")])
    graph = build_graph(
        make_deps(
            model=model,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.LOGISTICS),
        ),
        InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "dangling"}}
    await graph.aupdate_state(
        config,
        {
            "messages": [
                HumanMessage("旧问题", id="old-h"),
                AIMessage(
                    "",
                    id="old-a",
                    tool_calls=[
                        {
                            "name": "query_order",
                            "args": {"order_id": "1001"},
                            "id": "old-call",
                            "type": "tool_call",
                        }
                    ],
                ),
            ]
        },
    )

    _, final = await _collect(graph, _input("订单 1001 的物流", "new-h"), thread="dangling")

    ids = [message.id for message in final.values["messages"]]
    assert "old-a" not in ids and "old-h" not in ids
    assert final.values["reply"] == "新回答"


@pytest.mark.asyncio
async def test_refund_route_waits_for_order():
    async def understand(question, history, *, selected_order_id=None):
        return QueryUnderstanding("我要退款", [], None, True)

    graph = build_graph(
        make_deps(
            model=ScriptedChatModel([]),
            understand_query=understand,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.REFUND),
        ),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("我要退款"))
    stages = _stages(chunks)

    assert "acquire_order" in stages and "agent" not in stages
    assert any(
        chunk["data"].get("type") == "order_select"
        for chunk in chunks
        if chunk.get("type") == "custom"
    )
    assert final.values["awaiting_slot"] == "order_id"


@pytest.mark.asyncio
async def test_refund_route_with_order_retrieves_policy_and_agent():
    async def understand(question, history, *, selected_order_id=None):
        return QueryUnderstanding("订单 1001 能退吗", [], "1001", True)

    async def expand(question, order):
        return [question]

    async def retrieve_multi(queries, plan):
        return [_chunk()]

    async def assess(question, hits, *, context=None):
        return EvidenceDecision(status="ok", reason="够", hits=[_chunk()])

    graph = build_graph(
        make_deps(
            model=ScriptedChatModel([text_chunks("按退货政策，这一单可以退。")]),
            understand_query=understand,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.REFUND),
            expand_queries=expand,
            retrieve_multi=retrieve_multi,
            assess=assess,
        ),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("订单 1001 能退吗"))
    stages = _stages(chunks)

    assert stages == [
        "resolve_coreference",
        "classify_intent",
        "route_by_intent",
        "acquire_order",
        "retrieve_policy",
        "confidence_gate",
        "agent",
        "offer_refund",
        "finalize_log",
    ]
    assert any(
        chunk["data"].get("type") == "refund_form"
        for chunk in chunks
        if chunk.get("type") == "custom"
    )
    assert final.values["refund_order"]["order_id"] == "1001"


@pytest.mark.asyncio
async def test_resume_turn_skips_classifier():
    selected = list_orders_for_user("u1")[0]["order_id"]

    async def understand(question, history, *, selected_order_id=None):
        if selected_order_id:
            return QueryUnderstanding(
                f"订单 {selected_order_id} 能退吗",
                [],
                selected_order_id,
                True,
            )
        return QueryUnderstanding(question, [], None, True)

    async def expand(question, order):
        return [question]

    async def retrieve_multi(queries, plan):
        return [_chunk()]

    async def assess(question, hits, *, context=None):
        return EvidenceDecision(status="ok", reason="够", hits=[_chunk()])

    graph = build_graph(
        make_deps(
            model=ScriptedChatModel([text_chunks("按退货政策，这一单可以退。")]),
            understand_query=understand,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.REFUND),
            expand_queries=expand,
            retrieve_multi=retrieve_multi,
            assess=assess,
        ),
        InMemorySaver(),
    )

    config = {"configurable": {"thread_id": "resume"}}
    await _collect(graph, _input("我要退款", "h1"), thread="resume")
    second = {
        **_input("我选择订单 X，继续申请退款", "h2"),
        "selected_order_id": selected,
    }
    chunks, final = await _collect(graph, second, thread="resume")
    stages = _stages(chunks)

    assert "classify_intent" not in stages
    assert "route_by_intent" not in stages
    resolved = [
        chunk["data"]
        for chunk in chunks
        if chunk.get("type") == "custom"
        and chunk["data"].get("type") == "stage"
        and chunk["data"].get("node") == "resolve_coreference"
    ]
    assert resolved[-1]["resume"] is True
    assert final.values["refund_order"]["order_id"] == selected


@pytest.mark.asyncio
async def test_business_agent_does_not_emit_refund_form():
    model = ScriptedChatModel([text_chunks("物流运输中")])

    graph = build_graph(
        make_deps(
            model=model,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.LOGISTICS),
        ),
        InMemorySaver(),
    )

    chunks, _ = await _collect(graph, _input("订单 1001 的物流到哪了"))

    assert not any(
        chunk["data"].get("type") == "refund_form"
        for chunk in chunks
        if chunk.get("type") == "custom"
    )


@pytest.mark.asyncio
async def test_refund_policy_without_order_skips_selector_and_form():
    async def understand(question, history, *, selected_order_id=None):
        return QueryUnderstanding("退货政策是什么", [], None, False)

    async def expand(question, order):
        return [question]

    async def retrieve_multi(queries, plan):
        return [_chunk()]

    async def assess(question, hits, *, context=None):
        return EvidenceDecision(status="ok", reason="够", hits=[_chunk()])

    graph = build_graph(
        make_deps(
            model=ScriptedChatModel([text_chunks("七天无理由退货。")]),
            understand_query=understand,
            classify_intent=lambda q, history_ctx=None: _intent(Intent.REFUND),
            expand_queries=expand,
            retrieve_multi=retrieve_multi,
            assess=assess,
        ),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("退货政策是什么"))
    names = [
        chunk["data"].get("type")
        for chunk in chunks
        if chunk.get("type") == "custom"
    ]
    stages = _stages(chunks)

    assert "order_select" not in names
    assert "refund_form" not in names
    assert "acquire_order" in stages
    assert "retrieve_policy" in stages and "agent" in stages
    assert final.values["refund_order"] is None


async def _hits():
    return [_chunk()]


async def _intent(intent: Intent) -> IntentClassification:
    return IntentClassification(intent=intent, confidence=0.9)
