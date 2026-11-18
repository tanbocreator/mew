"""证据闸门：重排阈值短路、自评分支与 fail-open。"""

import asyncio

import pytest

from app.config import settings
from app.rag.gate import FAIL_OPEN_REASON, EvidenceCheck, assess_evidence
from app.rag.retrieval import RetrievedChunk


class FakeRunner:
    def __init__(self, owner):
        self.owner = owner

    async def ainvoke(self, messages):
        self.owner.messages = messages
        if self.owner.delay:
            await asyncio.sleep(self.owner.delay)
        if self.owner.exc is not None:
            raise self.owner.exc
        return self.owner.check


class FakeModel:
    def __init__(self, check=None, *, exc=None, delay=0.0):
        self.check = check
        self.exc = exc
        self.delay = delay
        self.messages = None
        self.schema = None
        self.method = None
        self.calls = 0

    def with_structured_output(self, schema, method=None):
        self.schema = schema
        self.method = method
        self.calls += 1
        return FakeRunner(self)


def _hit(
    chunk_id=1,
    *,
    rerank_score=0.8,
    section_path="配送与运费 > 运费标准",
):
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=0.5,
        rerank_score=rerank_score,
        category="配送与运费",
        questions="运费标准",
        answer="满 99 元免运费。",
        section_path=section_path,
        content_type="policy",
        is_key_clause=False,
    )


@pytest.mark.asyncio
async def test_empty_hits_is_not_found_without_model_call():
    model = FakeModel()

    decision = await assess_evidence("运费多少", [], model=model)

    assert decision.status == "not_found"
    assert decision.hits == []
    assert model.calls == 0


@pytest.mark.asyncio
async def test_low_rerank_top1_is_refused_without_model_call(monkeypatch):
    monkeypatch.setattr(settings, "rag_rerank_min_score", 0.3)
    model = FakeModel()

    decision = await assess_evidence(
        "运费多少", [_hit(rerank_score=0.12)], model=model
    )

    assert decision.status == "refused"
    assert decision.source == "retrieval_low_conf"
    assert "0.12" in decision.reason
    assert "0.30" in decision.reason
    assert model.calls == 0


@pytest.mark.asyncio
async def test_hybrid_hits_without_rerank_score_go_to_self_check():
    model = FakeModel(EvidenceCheck(useful=True, reason="证据够"))

    decision = await assess_evidence(
        "运费多少", [_hit(rerank_score=None)], model=model
    )

    assert model.calls == 1
    assert decision.status == "ok"


@pytest.mark.asyncio
async def test_self_check_false_is_refused_with_self_check_source():
    model = FakeModel(EvidenceCheck(useful=False, reason="缺退货地址"))

    decision = await assess_evidence("怎么退货", [_hit()], model=model)

    assert decision.status == "refused"
    assert decision.source == "self_check"
    assert decision.reason == "缺退货地址"


@pytest.mark.asyncio
async def test_self_check_true_is_ok():
    model = FakeModel(EvidenceCheck(useful=True, reason="有运费标准"))

    decision = await assess_evidence("运费多少", [_hit()], model=model)

    assert decision.status == "ok"
    assert decision.reason == "有运费标准"


@pytest.mark.asyncio
async def test_self_check_uses_function_calling_and_includes_evidence():
    model = FakeModel(EvidenceCheck(useful=True, reason="够"))

    await assess_evidence("运费多少", [_hit()], model=model)

    assert model.schema is EvidenceCheck
    assert model.method == "function_calling"
    human = model.messages[-1].content
    assert "用户问题：运费多少" in human
    assert "找到 1 条证据" in human
    assert "问：运费标准" in human


@pytest.mark.asyncio
async def test_self_check_failure_fails_open(caplog):
    model = FakeModel(exc=RuntimeError("上游 500"))

    with caplog.at_level("WARNING"):
        decision = await assess_evidence("运费多少", [_hit()], model=model)

    assert decision.status == "ok"
    assert decision.reason == FAIL_OPEN_REASON
    assert "自评失败" in caplog.text


@pytest.mark.asyncio
async def test_self_check_timeout_fails_open():
    model = FakeModel(EvidenceCheck(useful=False, reason="缺"), delay=1.0)

    decision = await assess_evidence(
        "运费多少", [_hit()], model=model, timeout=0.01
    )

    assert decision.status == "ok"
    assert decision.reason == FAIL_OPEN_REASON


@pytest.mark.asyncio
async def test_decision_reason_is_truncated():
    model = FakeModel(EvidenceCheck(useful=False, reason="x" * 2000))

    decision = await assess_evidence("运费多少", [_hit()], model=model)

    assert len(decision.reason) == 1000
