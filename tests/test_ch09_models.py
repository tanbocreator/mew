"""ch09 新表与 low_confidence 新列的 ORM 往返（SQLite 内存库）。"""

import pytest

from app.models import EvalRun, LowConfidenceQuestion, ReviewQueue


@pytest.mark.asyncio
async def test_review_queue_orm_roundtrip(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        row = ReviewQueue(
            normalized_question="支持货到付款吗",
            ai_suggested_answer="暂不支持",
        )
        s.add(row)
        await s.commit()
        assert row.review_status == "待审"
        assert row.occurrence_count == 1
        assert row.created_at is not None
        assert row.updated_at is not None


@pytest.mark.asyncio
async def test_eval_run_orm_roundtrip(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        row = EvalRun(
            triggered_by="手动",
            dataset_size=40,
            metrics={"recall_at_5": 0.8, "faithfulness": 0.9},
        )
        s.add(row)
        await s.commit()
        assert row.metrics == {"recall_at_5": 0.8, "faithfulness": 0.9}
        assert row.created_at is not None
        assert row.triggered_by == "手动"


@pytest.mark.asyncio
async def test_low_confidence_new_columns_default_null(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        row = LowConfidenceQuestion(
            conversation_id=None,
            raw_question="问题",
            source="self_check",
            reason="r",
        )
        s.add(row)
        await s.commit()
        assert row.retrieved_chunks is None
        assert row.matched_review_id is None
