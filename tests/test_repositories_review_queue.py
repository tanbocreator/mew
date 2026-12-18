"""review_queue 仓储：新建/归并同事务回写落点、审核状态、列表与详情。"""

import pytest

from app.models import LowConfidenceQuestion, ReviewQueue
from app.repositories.low_confidence import insert_low_confidence
from app.repositories.review_queue import (
    create_and_link,
    create_gap,
    get_gap,
    increment_occurrence,
    list_merged_raw,
    list_queue,
    mark_approved,
    mark_rejected,
    merge_and_link,
)


async def _add_raw(factory, question: str = "原话") -> int:
    async with factory() as s:
        return await insert_low_confidence(
            s,
            conversation_id=None,
            raw_question=question,
            source="self_check",
            reason=None,
        )


@pytest.mark.asyncio
async def test_create_and_link_inserts_gap_and_sets_matched(sqlite_session_factory):
    raw_id = await _add_raw(sqlite_session_factory, "支持货到付款吗")

    async with sqlite_session_factory() as s:
        gap_id = await create_and_link(
            s,
            normalized_question="支持货到付款吗？",
            ai_suggested_answer="暂不支持货到付款。",
            low_confidence_id=raw_id,
        )

    async with sqlite_session_factory() as s:
        gap = await s.get(ReviewQueue, gap_id)
        raw = await s.get(LowConfidenceQuestion, raw_id)
    assert gap is not None
    assert gap.occurrence_count == 1
    assert gap.review_status == "待审"
    assert raw.matched_review_id == gap_id


@pytest.mark.asyncio
async def test_merge_and_link_increments_count_without_new_row(
    sqlite_session_factory,
):
    raw1 = await _add_raw(sqlite_session_factory, "能货到付款吗")
    async with sqlite_session_factory() as s:
        gap_id = await create_and_link(
            s,
            normalized_question="支持货到付款吗？",
            ai_suggested_answer="暂不支持",
            low_confidence_id=raw1,
        )

    raw2 = await _add_raw(sqlite_session_factory, "货到付款可以不")
    async with sqlite_session_factory() as s:
        await merge_and_link(s, gap_id=gap_id, low_confidence_id=raw2)

    async with sqlite_session_factory() as s:
        gaps = await list_queue(s, status="待审")
        raw = await s.get(LowConfidenceQuestion, raw2)
    assert len(gaps) == 1
    assert gaps[0].occurrence_count == 2
    assert raw.matched_review_id == gap_id


@pytest.mark.asyncio
async def test_list_merged_raw_only_returns_this_gap_in_id_order(
    sqlite_session_factory,
):
    raw1 = await _add_raw(sqlite_session_factory, "第一条")
    raw2 = await _add_raw(sqlite_session_factory, "第二条")
    other = await _add_raw(sqlite_session_factory, "别人的")

    async with sqlite_session_factory() as s:
        gap_id = await create_and_link(
            s,
            normalized_question="标准问题？",
            ai_suggested_answer="答",
            low_confidence_id=raw1,
        )
        await merge_and_link(s, gap_id=gap_id, low_confidence_id=raw2)
        await create_gap(
            s,
            normalized_question="另一个问题？",
            ai_suggested_answer="答2",
        )

    async with sqlite_session_factory() as s:
        merged = await list_merged_raw(s, gap_id)
    assert [row.id for row in merged] == [raw1, raw2]
    assert other not in [row.id for row in merged]


@pytest.mark.asyncio
async def test_mark_approved_and_rejected(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        gap_id = await create_gap(
            s,
            normalized_question="原问题？",
            ai_suggested_answer="草稿",
        )

    async with sqlite_session_factory() as s:
        await mark_approved(
            s,
            gap_id,
            approved_answer="核准答案",
            normalized_question="改后的问题？",
        )
        gap = await s.get(ReviewQueue, gap_id)
        assert gap.review_status == "通过"
        assert gap.approved_answer == "核准答案"
        assert gap.normalized_question == "改后的问题？"

    async with sqlite_session_factory() as s:
        gap2_id = await create_gap(
            s,
            normalized_question="再一个问题？",
            ai_suggested_answer="草稿",
        )
        await mark_rejected(s, gap2_id)
        gap2 = await s.get(ReviewQueue, gap2_id)
        assert gap2.review_status == "驳回"


@pytest.mark.asyncio
async def test_list_queue_filters_and_orders_desc(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        id1 = await create_gap(
            s, normalized_question="q1", ai_suggested_answer="a1"
        )
        id2 = await create_gap(
            s, normalized_question="q2", ai_suggested_answer="a2"
        )
        id3 = await create_gap(
            s, normalized_question="q3", ai_suggested_answer="a3"
        )
        await mark_approved(s, id2, approved_answer="a2")

    async with sqlite_session_factory() as s:
        pending = await list_queue(s, status="待审")
        approved = await list_queue(s, status="通过")
        everything = await list_queue(s)
    assert [g.id for g in pending] == [id3, id1]
    assert [g.id for g in approved] == [id2]
    assert [g.id for g in everything] == [id3, id2, id1]


@pytest.mark.asyncio
async def test_get_gap_missing_returns_none(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        assert await get_gap(s, 9999) is None


@pytest.mark.asyncio
async def test_increment_occurrence_only_touches_count(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        gap_id = await create_gap(
            s, normalized_question="q", ai_suggested_answer="a"
        )
        await increment_occurrence(s, gap_id)
        gap = await s.get(ReviewQueue, gap_id)
        assert gap.occurrence_count == 2


@pytest.mark.asyncio
async def test_mark_transitions_are_conditional_on_pending(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        gap_id = await create_gap(
            s, normalized_question="q", ai_suggested_answer="a"
        )
        first = await mark_approved(s, gap_id, approved_answer="第一次")
        second = await mark_approved(s, gap_id, approved_answer="第二次")
        rejected = await mark_rejected(s, gap_id)
        row = await s.get(ReviewQueue, gap_id)

    assert first is True
    assert second is False
    assert rejected is False
    assert row.review_status == "通过"
    assert row.approved_answer == "第一次"


@pytest.mark.asyncio
async def test_merge_and_link_refuses_non_pending_gap(sqlite_session_factory):
    raw_id = await _add_raw(sqlite_session_factory, "原话")
    async with sqlite_session_factory() as s:
        gap_id = await create_gap(
            s, normalized_question="已通过？", ai_suggested_answer="答"
        )
        await mark_approved(s, gap_id, approved_answer="答")
        merged = await merge_and_link(
            s, gap_id=gap_id, low_confidence_id=raw_id
        )
        row = await s.get(ReviewQueue, gap_id)
        raw = await s.get(LowConfidenceQuestion, raw_id)

    assert merged is False
    assert row.occurrence_count == 1
    assert raw.matched_review_id is None
