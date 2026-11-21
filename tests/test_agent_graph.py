"""整张图的集成：四出口、证据闸、检查点累积与尾轮修复。"""

from dataclasses import asdict

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph
from app.agent.state import Intent
from app.prompts.intent import IntentClassification
from app.prompts.workflow import CHITCHAT_REPLY, COMPLAINT_REPLY
from app.rag.gate import EvidenceDecision
from app.rag.retrieval import RetrievedChunk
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

    async def retrieve(question: str):
        return [_chunk()]

    async def assess(question: str, hits):
        return EvidenceDecision(status="ok", reason="够", hits=[_chunk()])

    graph = build_graph(
        make_deps(
            model=model,
            retrieve=retrieve,
            assess=assess,
            classify_intent=lambda q: _intent(Intent.REFUND),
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
    assert "满 99 包邮" in system.content


@pytest.mark.asyncio
async def test_weak_evidence_routes_to_fallback_without_agent():
    model = ScriptedChatModel([])  # 被调用就 AssertionError

    async def assess(question: str, hits):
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
            retrieve=lambda q: _hits(),
            assess=assess,
            record_low_confidence=record,
            classify_intent=lambda q: _intent(Intent.PRODUCT),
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

    async def retrieve(question: str):
        raise AssertionError("业务数据类不应预检索")

    graph = build_graph(
        make_deps(
            model=model,
            retrieve=retrieve,
            classify_intent=lambda q: _intent(Intent.LOGISTICS),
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
            classify_intent=lambda q: _intent(Intent.COMPLAINT),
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
            classify_intent=lambda q: _intent(Intent.CHITCHAT),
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

    async def broken(question: str):
        raise RuntimeError("分类器挂了")

    graph = build_graph(
        make_deps(model=model, classify_intent=broken),
        InMemorySaver(),
    )

    chunks, final = await _collect(graph, _input("那它呢"))

    assert final.values["intent"] == "售后"
    assert final.values["exit_route"] == "business"
    assert "agent" in _stages(chunks)


@pytest.mark.asyncio
async def test_checkpoint_accumulates_two_turns():
    model = ScriptedChatModel([])
    graph = build_graph(
        make_deps(model=model, classify_intent=lambda q: _intent(Intent.CHITCHAT)),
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
async def test_dangling_tail_is_removed_before_agent():
    model = ScriptedChatModel([text_chunks("新回答")])
    graph = build_graph(
        make_deps(
            model=model,
            classify_intent=lambda q: _intent(Intent.LOGISTICS),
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


async def _hits():
    return [_chunk()]


async def _intent(intent: Intent) -> IntentClassification:
    return IntentClassification(intent=intent, confidence=0.9, reason="test")
