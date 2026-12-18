"""知识检索节点与置信度闸：确定性 evidence_confidence、三档结果、故障分流、落池快照。"""

import asyncio
from dataclasses import asdict

import pytest

from app.agent.nodes import Nodes, gate_key
from app.config import settings
from app.rag.evidence import snapshot_hits
from app.rag.retrieval import RetrievedChunk
from tests.agent_fakes import make_deps


def _chunk(
    chunk_id: int = 1,
    answer: str = "满 99 包邮",
    rerank_score: float | None = 0.78,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=0.91,
        rerank_score=rerank_score,
        category="配送与运费",
        questions="邮费是多少",
        answer=answer,
        section_path="配送与运费 > 邮费",
        content_type="faq",
        is_key_clause=False,
    )


def _nodes(**kwargs):
    events: list[dict] = []
    nodes = Nodes(make_deps(**kwargs), emit=events.append)
    return nodes, events


@pytest.mark.asyncio
async def test_retrieve_knowledge_stores_dict_candidates():
    chunk = _chunk()

    async def retrieve(question: str, plan) -> list[RetrievedChunk]:
        assert question == "邮费是多少"
        return [chunk]

    nodes, events = _nodes(retrieve=retrieve)

    update = await nodes.retrieve_knowledge(
        {"resolved_query": "邮费是多少", "turn_id": "t"}
    )

    assert update == {
        "candidates": [asdict(chunk)],
        "retrieval_error": None,
        "retrieval_snapshot": snapshot_hits(
            [chunk], settings.low_confidence_snapshot_top_n
        ),
    }
    assert events[0]["node"] == "retrieve_knowledge"


@pytest.mark.asyncio
async def test_retrieve_knowledge_timeout_sets_retrieval_error(monkeypatch):
    async def slow(question: str, plan) -> list[RetrievedChunk]:
        await asyncio.sleep(1)
        return [_chunk()]

    monkeypatch.setattr(settings, "rag_tool_timeout_seconds", 0.01)
    nodes, _ = _nodes(retrieve=slow)

    update = await nodes.retrieve_knowledge(
        {"resolved_query": "邮费是多少", "turn_id": "t"}
    )

    assert update["candidates"] == []
    assert "TimeoutError" in update["retrieval_error"]


@pytest.mark.asyncio
async def test_gate_ok_builds_evidence_and_citations(monkeypatch):
    monkeypatch.setattr(settings, "evidence_confidence_threshold", 0.5)
    chunk = _chunk()

    nodes, events = _nodes()

    update = await nodes.confidence_gate(
        {
            "resolved_query": "邮费是多少",
            "candidates": [asdict(chunk)],
            "turn_id": "t",
        }
    )

    assert update["gate_status"] == "ok"
    assert update["gate_reason"].startswith("evidence_confidence=")
    assert ">= 阈值 0.500" in update["gate_reason"]
    assert "找到 1 条证据" in update["evidence"]
    assert "[1]" in update["evidence"]
    assert update["citations"][0]["n"] == 1
    assert update["citations"][0]["chunk_id"] == 1
    citation_events = [e for e in events if e.get("type") == "citations"]
    assert citation_events and citation_events[0]["items"][0]["n"] == 1
    stage = [e for e in events if e.get("type") == "stage"][-1]
    assert stage["evidence_confidence"] >= 0.5


@pytest.mark.asyncio
async def test_gate_low_confidence_refuses_and_records_snapshot(monkeypatch):
    monkeypatch.setattr(settings, "evidence_confidence_threshold", 0.5)
    recorded: list[dict] = []

    async def record(**kwargs) -> bool:
        recorded.append(kwargs)
        return True

    low_chunks = [_chunk(1, rerank_score=0.1), _chunk(2, rerank_score=0.05)]
    nodes, events = _nodes(record_low_confidence=record)

    update = await nodes.confidence_gate(
        {
            "resolved_query": "邮费是多少",
            "candidates": [asdict(c) for c in low_chunks],
            "conversation_id": 7,
            "turn_id": "t",
        }
    )

    assert update["gate_status"] == "refused"
    assert update["evidence"] is None
    assert update["citations"] == []
    assert "evidence_confidence=" in update["gate_reason"]
    assert "< 阈值 0.500" in update["gate_reason"]
    assert recorded[0]["source"] == "retrieval_low_conf"
    assert "evidence_confidence=" in recorded[0]["reason"]
    assert "< 阈值" in recorded[0]["reason"]
    assert recorded[0]["conversation_id"] == 7
    assert recorded[0]["retrieved_chunks"][0]["chunk_id"] == 1
    assert not [e for e in events if e.get("type") == "citations"]
    stage = [e for e in events if e.get("type") == "stage"][-1]
    assert stage["evidence_confidence"] < 0.5


@pytest.mark.asyncio
async def test_gate_not_found_records_empty_snapshot():
    recorded: list[dict] = []

    async def record(**kwargs) -> bool:
        recorded.append(kwargs)
        return True

    nodes, events = _nodes(record_low_confidence=record)

    update = await nodes.confidence_gate(
        {
            "resolved_query": "有以旧换新吗",
            "candidates": [],
            "conversation_id": 7,
            "turn_id": "t",
        }
    )

    assert update["gate_status"] == "not_found"
    assert update["citations"] == []
    assert recorded[0]["source"] == "retrieval_low_conf"
    assert recorded[0]["conversation_id"] == 7
    assert recorded[0]["retrieved_chunks"] == []
    assert "无命中" in recorded[0]["reason"]
    assert not [e for e in events if e.get("type") == "citations"]


@pytest.mark.asyncio
async def test_gate_error_skips_pool():
    async def record(**kwargs) -> bool:
        raise AssertionError("故障分支不应写低置信度池")

    nodes, events = _nodes(record_low_confidence=record)

    update = await nodes.confidence_gate(
        {
            "resolved_query": "邮费是多少",
            "candidates": [],
            "retrieval_error": "RagConfigError: 模型没装",
            "turn_id": "t",
        }
    )

    assert update["gate_status"] == "error"
    assert "RagConfigError" in update["gate_reason"]
    assert events[-1]["node"] == "confidence_gate"
    assert events[-1].get("evidence_confidence") is None


def test_gate_route_mapping():
    assert gate_key({"gate_status": "ok"}) == "ok"
    assert gate_key({"gate_status": "error"}) == "error"
    assert gate_key({"gate_status": "not_found"}) == "weak"
    assert gate_key({"gate_status": "refused"}) == "weak"
    assert gate_key({}) == "weak"


@pytest.mark.asyncio
async def test_gate_refund_with_hits_bypasses_confidence(monkeypatch):
    monkeypatch.setattr(settings, "evidence_confidence_threshold", 0.99)

    async def record(**kwargs) -> bool:
        raise AssertionError("退款子流程有政策证据时不应写池")

    nodes, events = _nodes(record_low_confidence=record)

    update = await nodes.confidence_gate(
        {
            "resolved_query": "订单 1001 能退吗",
            "candidates": [asdict(_chunk(rerank_score=0.01))],
            "refund_order": {"order_id": "1001"},
            "turn_id": "t",
        }
    )

    assert update["gate_status"] == "ok"
    assert update["citations"]
    assert [event for event in events if event.get("type") == "citations"]


@pytest.mark.asyncio
async def test_gate_refund_without_hits_still_not_found():
    recorded: list[dict] = []

    async def record(**kwargs) -> bool:
        recorded.append(kwargs)
        return True

    nodes, _ = _nodes(record_low_confidence=record)

    update = await nodes.confidence_gate(
        {
            "resolved_query": "订单 1001 能退吗",
            "candidates": [],
            "refund_order": {"order_id": "1001"},
            "turn_id": "t",
        }
    )

    assert update["gate_status"] == "not_found"
    assert recorded[0]["retrieved_chunks"] == []


@pytest.mark.asyncio
async def test_retrieve_knowledge_empty_hits_snapshot_is_empty_list():
    async def retrieve(question: str, plan) -> list[RetrievedChunk]:
        return []

    nodes, _ = _nodes(retrieve=retrieve)

    update = await nodes.retrieve_knowledge(
        {"resolved_query": "邮费是多少", "turn_id": "t"}
    )

    assert update["candidates"] == []
    assert update["retrieval_snapshot"] == []
    assert update["retrieval_error"] is None


@pytest.mark.asyncio
async def test_retrieve_policy_also_records_snapshot():
    chunk = _chunk()

    async def expand(question, order):
        return [question]

    async def retrieve_multi(queries, plan):
        return [chunk]

    nodes, _ = _nodes(expand_queries=expand, retrieve_multi=retrieve_multi)

    update = await nodes.retrieve_policy(
        {
            "resolved_query": "订单 1001 能退吗",
            "refund_order": {"order_id": "1001"},
            "turn_id": "t",
        }
    )

    assert update["retrieval_error"] is None
    assert update["retrieval_snapshot"][0]["chunk_id"] == 1
    assert update["retrieval_snapshot"][0]["answer"] == "满 99 包邮"


@pytest.mark.asyncio
async def test_gate_rerank_degraded_reason_mentions_no_scores(monkeypatch):
    monkeypatch.setattr(settings, "evidence_confidence_threshold", 0.41)
    recorded: list[dict] = []

    async def record(**kwargs):
        recorded.append(kwargs)

    nodes, _ = _nodes(record_low_confidence=record)
    degraded = _chunk(rerank_score=None)

    update = await nodes.confidence_gate(
        {
            "resolved_query": "邮费是多少",
            "candidates": [asdict(degraded)],
            "turn_id": "t",
        }
    )

    assert update["gate_status"] == "refused"
    assert "无精排分（重排降级）" in update["gate_reason"]
    assert "无精排分（重排降级）" in recorded[0]["reason"]
