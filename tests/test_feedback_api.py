"""👎 反馈落池接口：检查点回捞快照、归属校验、降级与 👍 不落池。"""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select

from app.models import LowConfidenceQuestion
from app.repositories.conversations import create_conversation
from app.routers.feedback import create_feedback
from app.schemas import FeedbackRequest


class FakeGraph:
    def __init__(self, state=None, *, error: Exception | None = None):
        self._state = state
        self._error = error
        self.called = False

    async def aget_state(self, config):
        self.called = True
        if self._error is not None:
            raise self._error
        return self._state


async def _conversation(factory, user_id: str = "u1") -> int:
    async with factory() as session:
        return await create_conversation(session, user_id=user_id)


def _req(cid: int, **overrides) -> FeedbackRequest:
    data = {
        "conversation_id": cid,
        "user_id": "u1",
        "turn_id": "T1",
        "rating": "down",
        "question": "请求里的原话",
    }
    data.update(overrides)
    return FeedbackRequest(**data)


async def _pool_rows(factory):
    async with factory() as session:
        return list(
            await session.scalars(
                select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id)
            )
        )


async def _count(factory) -> int:
    async with factory() as session:
        return int(
            await session.scalar(
                select(func.count()).select_from(LowConfidenceQuestion)
            )
            or 0
        )


@pytest.mark.asyncio
async def test_down_uses_state_question_and_snapshot(sqlite_session_factory):
    cid = await _conversation(sqlite_session_factory)
    snap = [
        {
            "chunk_id": 1,
            "section_path": "配送与运费",
            "question": "邮费怎么算",
            "answer": "满 99 包邮",
            "score": 0.3,
            "rerank_score": 0.2,
        }
    ]
    graph = FakeGraph(
        SimpleNamespace(
            values={
                "turn_id": "T1",
                "user_message": "原话",
                "retrieval_snapshot": snap,
            }
        )
    )
    async with sqlite_session_factory() as session:
        out = await create_feedback(
            _req(cid, question="请求里的"), session=session, graph=graph
        )

    assert out["recorded"] is True and out["pool_id"] > 0
    rows = await _pool_rows(sqlite_session_factory)
    assert len(rows) == 1
    row = rows[0]
    assert row.source == "user_feedback"
    assert row.raw_question == "原话"
    assert row.retrieved_chunks == snap
    assert row.conversation_id == cid
    assert row.reason == "用户反馈未解决（👎）"


@pytest.mark.asyncio
async def test_down_no_retrieval_turn_snapshot_null(sqlite_session_factory):
    cid = await _conversation(sqlite_session_factory)
    graph = FakeGraph(
        SimpleNamespace(
            values={
                "turn_id": "T1",
                "user_message": "你好",
                "retrieval_snapshot": None,
            }
        )
    )
    async with sqlite_session_factory() as session:
        out = await create_feedback(_req(cid), session=session, graph=graph)

    assert out["recorded"] is True
    rows = await _pool_rows(sqlite_session_factory)
    assert rows[0].retrieved_chunks is None
    assert rows[0].raw_question == "你好"


@pytest.mark.asyncio
async def test_down_turn_mismatch_uses_request_question_and_null_snapshot(
    sqlite_session_factory,
):
    cid = await _conversation(sqlite_session_factory)
    graph = FakeGraph(
        SimpleNamespace(
            values={
                "turn_id": "OTHER",
                "user_message": "旧原话",
                "retrieval_snapshot": [{"chunk_id": 9}],
            }
        )
    )
    async with sqlite_session_factory() as session:
        out = await create_feedback(
            _req(cid, turn_id="T1", question="请求原话"),
            session=session,
            graph=graph,
        )

    assert out["recorded"] is True
    rows = await _pool_rows(sqlite_session_factory)
    assert rows[0].raw_question == "请求原话"
    assert rows[0].retrieved_chunks is None


@pytest.mark.asyncio
async def test_down_checkpoint_error_still_records(sqlite_session_factory):
    cid = await _conversation(sqlite_session_factory)
    graph = FakeGraph(error=RuntimeError("检查点挂了"))
    async with sqlite_session_factory() as session:
        out = await create_feedback(
            _req(cid, question="退回原话"), session=session, graph=graph
        )

    assert out["recorded"] is True
    rows = await _pool_rows(sqlite_session_factory)
    assert rows[0].raw_question == "退回原话"
    assert rows[0].retrieved_chunks is None


@pytest.mark.asyncio
async def test_up_records_nothing(sqlite_session_factory):
    cid = await _conversation(sqlite_session_factory)
    graph = FakeGraph(error=AssertionError("👍 不该读检查点"))
    async with sqlite_session_factory() as session:
        out = await create_feedback(
            _req(cid, rating="up"), session=session, graph=graph
        )

    assert out == {"recorded": False}
    assert await _count(sqlite_session_factory) == 0
    assert graph.called is False


@pytest.mark.asyncio
async def test_foreign_or_missing_conversation_404(sqlite_session_factory):
    cid = await _conversation(sqlite_session_factory, user_id="owner")
    async with sqlite_session_factory() as session:
        with pytest.raises(HTTPException) as exc:
            await create_feedback(_req(cid, user_id="intruder"), session=session, graph=FakeGraph())
    assert exc.value.status_code == 404
    async with sqlite_session_factory() as session:
        with pytest.raises(HTTPException) as exc2:
            await create_feedback(_req(9999), session=session, graph=FakeGraph())
    assert exc2.value.status_code == 404


@pytest.mark.asyncio
async def test_blank_question_without_state_match_400(sqlite_session_factory):
    cid = await _conversation(sqlite_session_factory)
    graph = FakeGraph(SimpleNamespace(values={"turn_id": "OTHER"}))
    async with sqlite_session_factory() as session:
        with pytest.raises(HTTPException) as exc:
            await create_feedback(
                _req(cid, question="   "), session=session, graph=graph
            )
    assert exc.value.status_code == 400
    assert await _count(sqlite_session_factory) == 0
