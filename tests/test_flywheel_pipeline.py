"""飞轮流水线核心：标准化 → 查重 → 归并/新建，失败退避不写落点。"""

import pytest
from sqlalchemy import select

from app.flywheel import process_pending_once
from app.models import LowConfidenceQuestion, ReviewQueue
from app.prompts.flywheel import GapDedupe, GapNormalization
from app.repositories.low_confidence import insert_low_confidence
from app.repositories.review_queue import create_gap


class FakeStructuredModel:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def with_structured_output(self, schema, method=None):
        self.calls.append(schema)
        return self

    async def ainvoke(self, messages):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


async def _add_raw(
    factory,
    question: str = "能货到付款吗",
    source: str = "self_check",
    snapshot=None,
) -> int:
    async with factory() as session:
        return await insert_low_confidence(
            session,
            conversation_id=None,
            raw_question=question,
            source=source,
            reason="缺知识",
            retrieved_chunks=snapshot,
        )


async def _gaps(factory):
    async with factory() as session:
        return list(
            await session.scalars(select(ReviewQueue).order_by(ReviewQueue.id))
        )


async def _raw(factory, row_id: int):
    async with factory() as session:
        return await session.get(LowConfidenceQuestion, row_id)


def _norm(q="支持货到付款吗？", a="暂不支持货到付款。") -> GapNormalization:
    return GapNormalization(normalized_question=q, suggested_answer=a)


@pytest.mark.asyncio
async def test_new_question_creates_gap_and_links(sqlite_session_factory):
    snap = [{"chunk_id": 1, "question": "付款方式", "answer": "仅支持在线支付"}]
    raw_id = await _add_raw(sqlite_session_factory, snapshot=snap)
    model = FakeStructuredModel([_norm()])

    processed = await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
    )

    assert processed == 1
    gaps = await _gaps(sqlite_session_factory)
    assert len(gaps) == 1
    assert gaps[0].normalized_question == "支持货到付款吗？"
    assert gaps[0].ai_suggested_answer == "暂不支持货到付款。"
    assert gaps[0].occurrence_count == 1
    assert gaps[0].review_status == "待审"
    row = await _raw(sqlite_session_factory, raw_id)
    assert row.matched_review_id == gaps[0].id


@pytest.mark.asyncio
async def test_duplicate_merges_and_increments(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        gap_id = await create_gap(
            s,
            normalized_question="支持货到付款吗？",
            ai_suggested_answer="暂不支持",
        )
    raw_id = await _add_raw(sqlite_session_factory, "货到付款可以不")
    model = FakeStructuredModel(
        [_norm(), GapDedupe(is_duplicate=True, matched_id=gap_id)]
    )

    processed = await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
    )

    assert processed == 1
    gaps = await _gaps(sqlite_session_factory)
    assert len(gaps) == 1
    assert gaps[0].id == gap_id
    assert gaps[0].occurrence_count == 2
    row = await _raw(sqlite_session_factory, raw_id)
    assert row.matched_review_id == gap_id


@pytest.mark.asyncio
async def test_hallucinated_matched_id_treated_as_new(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        existing_id = await create_gap(
            s, normalized_question="别的标准问题？", ai_suggested_answer="答案"
        )
    raw_id = await _add_raw(sqlite_session_factory)
    model = FakeStructuredModel(
        [_norm(), GapDedupe(is_duplicate=True, matched_id=9999)]
    )

    await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
    )

    gaps = await _gaps(sqlite_session_factory)
    assert len(gaps) == 2
    new_gap = [g for g in gaps if g.id != existing_id][0]
    assert new_gap.occurrence_count == 1
    assert (await _gaps(sqlite_session_factory))[0].occurrence_count == 1
    row = await _raw(sqlite_session_factory, raw_id)
    assert row.matched_review_id == new_gap.id


@pytest.mark.asyncio
async def test_no_pending_gaps_skips_dedupe_model_call(sqlite_session_factory):
    await _add_raw(sqlite_session_factory)
    model = FakeStructuredModel([_norm()])

    await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
    )

    assert model.calls == [GapNormalization]


@pytest.mark.asyncio
async def test_dedupe_false_creates_new(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        existing_id = await create_gap(
            s, normalized_question="怎么退货？", ai_suggested_answer="答案"
        )
    await _add_raw(sqlite_session_factory, "怎么换货")
    model = FakeStructuredModel(
        [_norm("怎么换货？", "联系客服换货"), GapDedupe(is_duplicate=False, matched_id=existing_id)]
    )

    await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
    )

    gaps = await _gaps(sqlite_session_factory)
    assert len(gaps) == 2


@pytest.mark.asyncio
async def test_failure_leaves_unmatched_and_sets_cooldown(sqlite_session_factory):
    raw_id = await _add_raw(sqlite_session_factory)
    model = FakeStructuredModel([TimeoutError("慢"), _norm()])
    cooldowns: dict[int, tuple[int, float]] = {}
    clock = [100.0]

    first = await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
        cooldowns=cooldowns,
        now=lambda: clock[0],
    )

    assert first == 0
    row = await _raw(sqlite_session_factory, raw_id)
    assert row.matched_review_id is None
    assert cooldowns[raw_id] == (1, 110.0)
    calls_after_failure = len(model.calls)

    # 冷却期内不调用模型
    clock[0] = 105.0
    second = await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
        cooldowns=cooldowns,
        now=lambda: clock[0],
    )
    assert second == 0
    assert len(model.calls) == calls_after_failure

    # 冷却结束重试成功
    clock[0] = 111.0
    third = await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
        cooldowns=cooldowns,
        now=lambda: clock[0],
    )
    assert third == 1
    assert raw_id not in cooldowns
    row = await _raw(sqlite_session_factory, raw_id)
    assert row.matched_review_id is not None


@pytest.mark.asyncio
async def test_batch_size_limits_rows(sqlite_session_factory):
    for index in range(3):
        await _add_raw(sqlite_session_factory, f"问题{index}")
    model = FakeStructuredModel(
        [
            _norm("标准问题0？", "答"),
            _norm("标准问题1？", "答"),
            GapDedupe(is_duplicate=False, matched_id=None),
        ]
    )

    processed = await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
        batch_size=2,
    )

    assert processed == 2
    async with sqlite_session_factory() as s:
        unmatched = list(
            await s.scalars(
                select(LowConfidenceQuestion).where(
                    LowConfidenceQuestion.matched_review_id.is_(None)
                )
            )
        )
    assert len(unmatched) == 1


@pytest.mark.asyncio
async def test_normalize_truncates_overlong_question_to_512(sqlite_session_factory):
    await _add_raw(sqlite_session_factory)
    long_question = "问" * 600
    model = FakeStructuredModel(
        [_norm(long_question, "答")]
    )

    await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
    )

    gaps = await _gaps(sqlite_session_factory)
    assert len(gaps) == 1
    assert len(gaps[0].normalized_question) == 512


@pytest.mark.asyncio
async def test_dedupe_to_non_pending_gap_falls_back_to_new_gap(
    sqlite_session_factory, monkeypatch
):
    from app.repositories.review_queue import mark_approved

    async with sqlite_session_factory() as s:
        approved_id = await create_gap(
            s, normalized_question="已通过的问题？", ai_suggested_answer="答"
        )
        await mark_approved(s, approved_id, approved_answer="答")
    raw_id = await _add_raw(sqlite_session_factory, "新问题")
    model = FakeStructuredModel([_norm("新问题？", "答")])

    async def fake_find_duplicate(*args, **kwargs):
        return approved_id

    monkeypatch.setattr("app.flywheel.find_duplicate", fake_find_duplicate)

    await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
    )

    gaps = await _gaps(sqlite_session_factory)
    assert len(gaps) == 2
    row = await _raw(sqlite_session_factory, raw_id)
    assert row.matched_review_id != approved_id
    assert row.matched_review_id is not None


@pytest.mark.asyncio
async def test_starvation_skips_cooled_head_and_reaches_later_row(
    sqlite_session_factory,
):
    raw_ids = []
    for index in range(16):
        raw_ids.append(await _add_raw(sqlite_session_factory, f"问题{index}"))
    cooldowns = {
        rid: (1, 1000.0) for rid in raw_ids[:15]
    }
    model = FakeStructuredModel([_norm("最后的问题？", "答")])

    processed = await process_pending_once(
        session_factory=sqlite_session_factory,
        model_factory=lambda: model,
        batch_size=1,
        cooldowns=cooldowns,
        now=lambda: 100.0,
    )

    assert processed == 1
    last = await _raw(sqlite_session_factory, raw_ids[15])
    assert last.matched_review_id is not None
    first = await _raw(sqlite_session_factory, raw_ids[0])
    assert first.matched_review_id is None
