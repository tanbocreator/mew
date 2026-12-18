"""retrieval_snapshot：每轮清空、query_faq 写入 artifacts、agent 节点回带 state。"""

import pytest
from langchain_core.messages import HumanMessage

from app.agent.nodes import Nodes
from app.agent.react import run_react_loop
from app.agent.understanding import QueryUnderstanding
from app.config import settings
from app.rag.evidence import snapshot_hits
from app.rag.gate import EvidenceDecision
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk
from app.tools import TOOLS_BY_NAME
from app.tools.runner import (
    TurnArtifacts,
    current_turn_artifacts,
    run_tool,
)
from tests.agent_fakes import (
    ScriptedChatModel,
    call_chunks,
    make_deps,
    text_chunks,
)


def _chunk(chunk_id: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=0.9,
        rerank_score=0.4,
        category="配送与运费",
        questions="邮费是多少",
        answer="满 99 包邮",
        section_path="配送与运费 > 运费标准",
        content_type="policy",
        is_key_clause=False,
    )


def _call(name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": "call_1", "type": "tool_call"}


@pytest.mark.asyncio
async def test_resolve_coreference_normal_clears_previous_retrieval():
    nodes = Nodes(make_deps())

    update = await nodes.resolve_coreference(
        {
            "turn_id": "t",
            "user_message": "邮费是多少",
            "messages": [HumanMessage("邮费是多少", id="h1")],
            "candidates": [{"chunk_id": 1}],
            "citations": [{"n": 1}],
            "retrieval_snapshot": [{"chunk_id": 1}],
            "retrieval_error": "旧错误",
        }
    )

    assert update["candidates"] == []
    assert update["citations"] == []
    assert update["retrieval_snapshot"] is None
    assert update["retrieval_error"] is None


@pytest.mark.asyncio
async def test_resolve_coreference_resume_branch_also_clears():
    async def understand(question, history_ctx, *, selected_order_id=None):
        return QueryUnderstanding(
            "订单 1001 能退吗", [], selected_order_id, True
        )

    nodes = Nodes(make_deps(understand_query=understand))

    update = await nodes.resolve_coreference(
        {
            "turn_id": "t",
            "user_message": "选好了",
            "messages": [HumanMessage("选好了", id="h1")],
            "awaiting_slot": "order_id",
            "selected_order_id": "1001",
            "pending_intent": "退款退货",
            "pending_query": "我要退款",
            "candidates": [{"chunk_id": 1}],
            "citations": [{"n": 1}],
            "retrieval_snapshot": [{"chunk_id": 1}],
            "retrieval_error": "旧错误",
        }
    )

    assert update["resume_refund"] is True
    assert update["candidates"] == []
    assert update["citations"] == []
    assert update["retrieval_snapshot"] is None
    assert update["retrieval_error"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("hits", [[], [_chunk()]])
async def test_query_faq_writes_retrieval_snapshot_to_artifacts(
    monkeypatch, hits
):
    async def fake_plan(question):
        return QueryPlan(question, [])

    async def fake_retrieve(question, **kwargs):
        return hits

    async def fake_assess(question, hits):
        if not hits:
            return EvidenceDecision("not_found", None, [])
        return EvidenceDecision("ok", "够", hits)

    monkeypatch.setattr("app.tools.faq.build_query_plan", fake_plan)
    monkeypatch.setattr("app.tools.faq.retrieve", fake_retrieve)
    monkeypatch.setattr("app.tools.faq.assess_evidence", fake_assess)
    artifacts = TurnArtifacts()
    token = current_turn_artifacts.set(artifacts)
    try:
        await run_tool(
            TOOLS_BY_NAME["query_faq"],
            _call("query_faq", {"question": "邮费是多少"}),
        )
    finally:
        current_turn_artifacts.reset(token)

    expected = snapshot_hits(hits, settings.low_confidence_snapshot_top_n)
    assert artifacts.retrieval_snapshot == expected


@pytest.mark.asyncio
async def test_agent_loop_returns_query_faq_snapshot_in_state(monkeypatch):
    hit = _chunk()

    async def fake_plan(question):
        return QueryPlan(question, [])

    async def fake_retrieve(question, **kwargs):
        return [hit]

    async def fake_assess(question, hits):
        return EvidenceDecision("ok", "够", hits)

    monkeypatch.setattr("app.tools.faq.build_query_plan", fake_plan)
    monkeypatch.setattr("app.tools.faq.retrieve", fake_retrieve)
    monkeypatch.setattr("app.tools.faq.assess_evidence", fake_assess)

    model = ScriptedChatModel(
        [
            call_chunks(("query_faq", '{"question": "邮费是多少"}', "c1")),
            text_chunks("满 99 包邮"),
        ]
    )
    events: list[dict] = []
    result = await run_react_loop(
        make_deps(model=model),
        {
            "messages": [HumanMessage("邮费怎么算", id="h1")],
            "user_message": "邮费怎么算",
            "turn_id": "t",
            "conversation_id": 1,
        },
        events.append,
    )

    assert result["retrieval_snapshot"] == snapshot_hits(
        [hit], settings.low_confidence_snapshot_top_n
    )


@pytest.mark.asyncio
async def test_agent_loop_without_retrieval_omits_snapshot_key():
    model = ScriptedChatModel([text_chunks("直接回答")])
    events: list[dict] = []
    result = await run_react_loop(
        make_deps(model=model),
        {
            "messages": [HumanMessage("你好", id="h1")],
            "user_message": "你好",
            "turn_id": "t",
            "conversation_id": 1,
        },
        events.append,
    )

    assert "retrieval_snapshot" not in result
