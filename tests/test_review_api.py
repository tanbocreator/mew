"""待审队列审核 API：列表/详情/通过（走 add_reviewed_chunk）/驳回。"""

import pytest
from fastapi import HTTPException

from app.models import ReviewQueue
from app.repositories.low_confidence import insert_low_confidence
from app.repositories.review_queue import create_and_link, create_gap, mark_approved
from app.routers import review
from app.schemas import ReviewApproveRequest


async def _raw(factory, question: str, source: str = "self_check", snapshot=None) -> int:
    async with factory() as s:
        return await insert_low_confidence(
            s,
            conversation_id=None,
            raw_question=question,
            source=source,
            reason="测试原因",
            retrieved_chunks=snapshot,
        )


async def _gap(session, question="标准问题？") -> int:
    return await create_gap(
        session, normalized_question=question, ai_suggested_answer="示例答案"
    )


@pytest.mark.asyncio
async def test_list_queue_filters_status_and_validates(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        id1 = await _gap(s, "q1")
        id2 = await _gap(s, "q2")
        id3 = await _gap(s, "q3")
        await mark_approved(s, id2, approved_answer="a2")

    async with sqlite_session_factory() as s:
        pending = await review.list_queue(status="待审", session=s)
        all_rows = await review.list_queue(status=None, session=s)
        with pytest.raises(HTTPException) as exc:
            await review.list_queue(status="bogus", session=s)

    assert [item["id"] for item in pending["items"]] == [id3, id1]
    assert [item["id"] for item in all_rows["items"]] == [id3, id2, id1]
    assert pending["items"][0]["normalized_question"] == "q3"
    assert pending["items"][0]["occurrence_count"] == 1
    assert pending["items"][0]["ai_suggested_answer"] == "示例答案"
    assert isinstance(pending["items"][0]["created_at"], str)
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_detail_returns_raw_questions_in_order(sqlite_session_factory):
    snap = [{"chunk_id": 1, "question": "q", "answer": "a", "score": 0.1, "rerank_score": 0.2, "section_path": None}]
    raw1 = await _raw(sqlite_session_factory, "原话一", snapshot=snap)
    raw2 = await _raw(sqlite_session_factory, "原话二", source="user_feedback")
    async with sqlite_session_factory() as s:
        gap_id = await create_and_link(
            s,
            normalized_question="标准问题？",
            ai_suggested_answer="示例",
            low_confidence_id=raw1,
        )
        from app.repositories.review_queue import merge_and_link

        await merge_and_link(s, gap_id=gap_id, low_confidence_id=raw2)

    async with sqlite_session_factory() as s:
        detail = await review.queue_detail(gap_id, session=s)
        with pytest.raises(HTTPException) as exc:
            await review.queue_detail(9999, session=s)

    assert detail["id"] == gap_id
    raws = detail["raw_questions"]
    assert [r["id"] for r in raws] == [raw1, raw2]
    assert raws[0]["raw_question"] == "原话一"
    assert raws[0]["source"] == "self_check"
    assert raws[0]["reason"] == "测试原因"
    assert raws[0]["retrieved_chunks"] == snap
    assert raws[1]["source"] == "user_feedback"
    assert isinstance(raws[0]["created_at"], str)
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_approve_success_updates_review_row(sqlite_session_factory, monkeypatch):
    calls = []

    async def fake_add(**kwargs):
        calls.append(kwargs)
        return 77, "77"

    monkeypatch.setattr("app.routers.review.add_reviewed_chunk", fake_add)
    async with sqlite_session_factory() as s:
        gap_id = await _gap(s)

    async with sqlite_session_factory() as s:
        out = await review.approve(
            gap_id,
            ReviewApproveRequest(
                normalized_question=" 新问法 ", approved_answer=" 核准答案 "
            ),
            session=s,
        )
        row = await s.get(ReviewQueue, gap_id)

    assert out == {
        "id": gap_id,
        "review_status": "通过",
        "chunk_id": 77,
        "vector_id": "77",
    }
    assert calls == [{"question": "新问法", "answer": "核准答案"}]
    assert row.review_status == "通过"
    assert row.approved_answer == "核准答案"
    assert row.normalized_question == "新问法"


@pytest.mark.asyncio
async def test_approve_validations(sqlite_session_factory, monkeypatch):
    async def fake_add(**kwargs):
        return 1, "1"

    monkeypatch.setattr("app.routers.review.add_reviewed_chunk", fake_add)
    async with sqlite_session_factory() as s:
        gap_id = await _gap(s)
        done_id = await _gap(s, "已通过？")
        await mark_approved(s, done_id, approved_answer="a")

    async with sqlite_session_factory() as s:
        with pytest.raises(HTTPException) as exc_empty:
            await review.approve(
                gap_id, ReviewApproveRequest(approved_answer="   "), session=s
            )
        with pytest.raises(HTTPException) as exc_q:
            await review.approve(
                gap_id,
                ReviewApproveRequest(normalized_question="   ", approved_answer="答"),
                session=s,
            )
        with pytest.raises(HTTPException) as exc_404:
            await review.approve(
                9999, ReviewApproveRequest(approved_answer="答"), session=s
            )
        with pytest.raises(HTTPException) as exc_409:
            await review.approve(
                done_id, ReviewApproveRequest(approved_answer="答"), session=s
            )

    assert exc_empty.value.status_code == 400
    assert exc_q.value.status_code == 400
    assert exc_404.value.status_code == 404
    assert exc_409.value.status_code == 409


@pytest.mark.asyncio
async def test_approve_vectorize_failure_keeps_pending(sqlite_session_factory, monkeypatch):
    async def failing_add(**kwargs):
        raise RuntimeError("milvus down")

    monkeypatch.setattr("app.routers.review.add_reviewed_chunk", failing_add)
    async with sqlite_session_factory() as s:
        gap_id = await _gap(s)

    async with sqlite_session_factory() as s:
        with pytest.raises(HTTPException) as exc:
            await review.approve(
                gap_id, ReviewApproveRequest(approved_answer="答"), session=s
            )
        row = await s.get(ReviewQueue, gap_id)

    assert exc.value.status_code == 502
    assert row.review_status == "待审"
    assert row.approved_answer is None


@pytest.mark.asyncio
async def test_reject_flow(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        gap_id = await _gap(s)
        approved_id = await _gap(s, "已通过？")
        await mark_approved(s, approved_id, approved_answer="a")

    async with sqlite_session_factory() as s:
        out = await review.reject(gap_id, session=s)
        row = await s.get(ReviewQueue, gap_id)
        with pytest.raises(HTTPException) as exc_409:
            await review.reject(approved_id, session=s)
        with pytest.raises(HTTPException) as exc_404:
            await review.reject(9999, session=s)

    assert out == {"id": gap_id, "review_status": "驳回"}
    assert row.review_status == "驳回"
    assert exc_409.value.status_code == 409
    assert exc_404.value.status_code == 404


@pytest.mark.asyncio
async def test_approve_race_returns_409_and_does_not_overwrite(
    sqlite_session_factory, monkeypatch
):
    """点通过期间若缺口已被别人改成非待审，条件更新失败 → 409 且不覆盖答案。"""
    from app.repositories.review_queue import mark_approved

    async with sqlite_session_factory() as s:
        gap_id = await _gap(s)

    async def racing_add(**kwargs):
        async with sqlite_session_factory() as other:
            assert await mark_approved(other, gap_id, approved_answer="别人的答案")
        return 77, "77"

    monkeypatch.setattr("app.routers.review.add_reviewed_chunk", racing_add)

    async with sqlite_session_factory() as s:
        with pytest.raises(HTTPException) as exc:
            await review.approve(
                gap_id,
                ReviewApproveRequest(approved_answer="我的答案"),
                session=s,
            )
        s.expire_all()
        row = await s.get(ReviewQueue, gap_id)

    assert exc.value.status_code == 409
    assert row.review_status == "通过"
    assert row.approved_answer == "别人的答案"


@pytest.mark.asyncio
async def test_reject_race_returns_409(sqlite_session_factory, monkeypatch):
    from app.repositories.review_queue import mark_approved

    async with sqlite_session_factory() as s:
        gap_id = await _gap(s)

    real_reject = review.mark_rejected

    async def racing_reject(session, gid):
        async with sqlite_session_factory() as other:
            assert await mark_approved(other, gid, approved_answer="并发通过")
        return await real_reject(session, gid)

    monkeypatch.setattr(review, "mark_rejected", racing_reject)

    async with sqlite_session_factory() as s:
        with pytest.raises(HTTPException) as exc:
            await review.reject(gap_id, session=s)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_list_queue_empty_status_means_all(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        id1 = await _gap(s, "q1")
        id2 = await _gap(s, "q2")
        await mark_approved(s, id2, approved_answer="a2")

    async with sqlite_session_factory() as s:
        out = await review.list_queue(status="", session=s)
    assert [item["id"] for item in out["items"]] == [id2, id1]


@pytest.mark.asyncio
async def test_review_db_error_mapped_to_503(sqlite_session_factory, monkeypatch):
    from sqlalchemy.exc import SQLAlchemyError

    async def boom(*args, **kwargs):
        raise SQLAlchemyError("db down")

    monkeypatch.setattr("app.routers.review.list_queue_rows", boom)
    async with sqlite_session_factory() as s:
        with pytest.raises(HTTPException) as exc:
            await review.list_queue(status=None, session=s)
    assert exc.value.status_code == 503

    monkeypatch.setattr("app.routers.review.mark_approved", boom)
    async with sqlite_session_factory() as s:
        gap_id = await _gap(s)

    async def ok_add(**kwargs):
        return 1, "1"

    monkeypatch.setattr("app.routers.review.add_reviewed_chunk", ok_add)
    async with sqlite_session_factory() as s:
        with pytest.raises(HTTPException) as exc2:
            await review.approve(
                gap_id, ReviewApproveRequest(approved_answer="答"), session=s
            )
    assert exc2.value.status_code == 503
