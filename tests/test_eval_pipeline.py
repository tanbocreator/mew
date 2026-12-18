"""自动化评估流水线：算六项指标、写 eval_runs、失败整轮不写表。"""

import pytest
from sqlalchemy import select

from app.models import EvalRun
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk
from eval.run_eval_pipeline import EvalRoundError, run_round


def _item(eval_id: str = "T1", answerable: bool = True) -> dict:
    return {
        "id": eval_id,
        "bucket": "A_policy",
        "difficulty": "easy",
        "query": "q",
        "answerable": answerable,
        "category": None,
        "expected_evidence": [
            {"key": "cat|q", "contains": ["99"]}
        ]
        if answerable
        else [],
    }


def _hit(score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        score=score,
        rerank_score=score,
        category="cat",
        questions="q",
        answer="满 99 包邮",
        section_path="cat > sec",
        content_type="faq",
        is_key_clause=False,
    )


async def _hits():
    return [_hit()]


def _plans():
    return {"q": QueryPlan("q", [])}


async def _rows(factory):
    async with factory() as s:
        return list(await s.scalars(select(EvalRun)))


@pytest.mark.asyncio
async def test_run_round_computes_metrics_and_writes_row(sqlite_session_factory):
    async def fake_retrieve(query, **kwargs):
        return [_hit()]

    async def fake_faith(item, hits):
        return 1.0

    result = await run_round(
        "手动",
        session_factory=sqlite_session_factory,
        items=[_item("T1"), _item("T2", answerable=False)],
        plans=_plans(),
        retrieve_fn=fake_retrieve,
        faithfulness_fn=fake_faith,
    )

    assert result.dataset_size == 2
    assert result.triggered_by == "手动"
    assert result.run_id > 0
    assert set(result.metrics) == {
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
        "faithfulness",
    }
    assert result.metrics["recall_at_1"] == 1.0
    assert result.metrics["mrr_at_10"] == 1.0
    assert result.metrics["faithfulness"] == 1.0
    rows = await _rows(sqlite_session_factory)
    assert len(rows) == 1
    assert rows[0].triggered_by == "手动"
    assert rows[0].dataset_size == 2
    assert rows[0].metrics == result.metrics


@pytest.mark.asyncio
async def test_faithfulness_none_excluded_from_mean(sqlite_session_factory):
    async def fake_retrieve(query, **kwargs):
        return [_hit()]

    values = iter([None, 1.0])

    async def fake_faith(item, hits):
        return next(values)

    result = await run_round(
        "手动",
        session_factory=sqlite_session_factory,
        items=[_item("T1"), _item("T2")],
        plans={"q": QueryPlan("q", [])},
        retrieve_fn=fake_retrieve,
        faithfulness_fn=fake_faith,
    )
    assert result.metrics["faithfulness"] == 1.0


@pytest.mark.asyncio
async def test_all_faithfulness_none_fails_round_without_writing(
    sqlite_session_factory,
):
    async def fake_retrieve(query, **kwargs):
        return [_hit()]

    async def fake_faith(item, hits):
        return None

    with pytest.raises(EvalRoundError):
        await run_round(
            "手动",
            session_factory=sqlite_session_factory,
            items=[_item("T1")],
            plans=_plans(),
            retrieve_fn=fake_retrieve,
            faithfulness_fn=fake_faith,
        )
    assert await _rows(sqlite_session_factory) == []


@pytest.mark.asyncio
async def test_retrieval_failure_fails_round_without_writing(
    sqlite_session_factory,
):
    async def failing_retrieve(query, **kwargs):
        raise RuntimeError("milvus 挂了")

    with pytest.raises(EvalRoundError) as exc:
        await run_round(
            "手动",
            session_factory=sqlite_session_factory,
            items=[_item("T1"), _item("T2", answerable=False)],
            plans=_plans(),
            retrieve_fn=failing_retrieve,
            faithfulness_fn=lambda item, hits: None,
        )
    assert "milvus 挂了" in str(exc.value)
    assert await _rows(sqlite_session_factory) == []


@pytest.mark.asyncio
async def test_triggered_by_passed_through(sqlite_session_factory):
    async def fake_retrieve(query, **kwargs):
        return [_hit()]

    async def fake_faith(item, hits):
        return 0.8

    result = await run_round(
        "定时",
        session_factory=sqlite_session_factory,
        items=[_item("T1")],
        plans=_plans(),
        retrieve_fn=fake_retrieve,
        faithfulness_fn=fake_faith,
    )

    rows = await _rows(sqlite_session_factory)
    assert rows[0].id == result.run_id
    assert rows[0].triggered_by == "定时"


@pytest.mark.asyncio
async def test_rerank_degraded_hits_fail_round_without_writing(
    sqlite_session_factory,
):
    degraded = RetrievedChunk(
        chunk_id=1,
        score=0.9,
        rerank_score=None,
        category="cat",
        questions="q",
        answer="满 99 包邮",
        section_path="cat > sec",
        content_type="faq",
        is_key_clause=False,
    )

    async def fake_retrieve(query, **kwargs):
        return [degraded]

    async def fake_faith(item, hits):
        return 1.0

    with pytest.raises(EvalRoundError) as exc:
        await run_round(
            "手动",
            session_factory=sqlite_session_factory,
            items=[_item("T1")],
            plans=_plans(),
            retrieve_fn=fake_retrieve,
            faithfulness_fn=fake_faith,
        )
    assert "重排降级" in str(exc.value)
    assert await _rows(sqlite_session_factory) == []
