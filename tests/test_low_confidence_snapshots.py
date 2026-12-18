"""query_faq 三入口落池都带 retrieved_chunks 快照（新入口 user_feedback 之外的两个）。"""

import pytest

from app.rag.gate import EvidenceDecision
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk
from app.tools import TOOLS_BY_NAME
from app.tools.runner import run_tool


def _call(name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": "call_1", "type": "tool_call"}


def _hit(chunk_id=1) -> RetrievedChunk:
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


def _patch_faq(monkeypatch, *, hits, decision):
    calls = {"record": []}

    async def fake_plan(question):
        return QueryPlan(question, [])

    async def fake_retrieve(question, **kwargs):
        return hits

    async def fake_assess(question, hits):
        return decision

    async def fake_record(**kwargs):
        calls["record"].append(kwargs)
        return True

    monkeypatch.setattr("app.tools.faq.build_query_plan", fake_plan)
    monkeypatch.setattr("app.tools.faq.retrieve", fake_retrieve)
    monkeypatch.setattr("app.tools.faq.assess_evidence", fake_assess)
    monkeypatch.setattr("app.tools.faq.record_low_confidence", fake_record)
    return calls


@pytest.mark.asyncio
async def test_not_found_records_empty_snapshot(monkeypatch):
    calls = _patch_faq(
        monkeypatch, hits=[], decision=EvidenceDecision("not_found", None, [])
    )
    out = await run_tool(
        TOOLS_BY_NAME["query_faq"], _call("query_faq", {"question": "不存在"})
    )
    assert out.not_found is True
    rec = calls["record"][0]
    assert rec["source"] == "retrieval_low_conf"
    assert rec["retrieved_chunks"] == []


@pytest.mark.asyncio
async def test_self_check_refused_records_hits_snapshot(monkeypatch):
    hit = _hit()
    calls = _patch_faq(
        monkeypatch,
        hits=[hit],
        decision=EvidenceDecision(
            "refused", "证据不足", [hit], source="self_check"
        ),
    )
    out = await run_tool(
        TOOLS_BY_NAME["query_faq"], _call("query_faq", {"question": "怎么退货"})
    )
    assert out.refused is True
    rec = calls["record"][0]
    assert rec["source"] == "self_check"
    snap = rec["retrieved_chunks"]
    assert isinstance(snap, list) and snap[0]["chunk_id"] == 1
    assert snap[0]["question"] == "邮费是多少"
    assert snap[0]["answer"] == "满 99 包邮"
    assert snap[0]["rerank_score"] == 0.4
