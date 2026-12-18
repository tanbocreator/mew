"""低置信度池：写入成功、非法来源、DB 故障与超时一律不向上抛。"""

import asyncio
from pathlib import Path

import pytest
from sqlalchemy import func, select

from app.config import settings
from app.models import LowConfidenceQuestion
from app.rag import low_confidence
from app.rag.low_confidence import record_low_confidence


async def _count(factory) -> int:
    async with factory() as session:
        return int(
            await session.scalar(
                select(func.count()).select_from(LowConfidenceQuestion)
            )
            or 0
        )


@pytest.mark.asyncio
async def test_writes_row_and_returns_true(sqlite_session_factory):
    ok = await record_low_confidence(
        raw_question="冰箱怎么退货",
        source="self_check",
        reason="缺退货流程",
        conversation_id=None,
        session_factory=sqlite_session_factory,
    )

    assert ok is True
    async with sqlite_session_factory() as session:
        row = await session.scalar(select(LowConfidenceQuestion))
    assert row.raw_question == "冰箱怎么退货"
    assert row.source == "self_check"
    assert row.reason == "缺退货流程"
    assert row.conversation_id is None


@pytest.mark.asyncio
async def test_conversation_id_may_be_none(sqlite_session_factory):
    ok = await record_low_confidence(
        raw_question="问题",
        source="retrieval_low_conf",
        reason=None,
        conversation_id=None,
        session_factory=sqlite_session_factory,
    )

    assert ok is True
    assert await _count(sqlite_session_factory) == 1


@pytest.mark.asyncio
async def test_invalid_source_raises_value_error(sqlite_session_factory):
    with pytest.raises(ValueError):
        await record_low_confidence(
            raw_question="问题",
            source="bogus_source",
            reason=None,
            conversation_id=None,
            session_factory=sqlite_session_factory,
        )
    assert await _count(sqlite_session_factory) == 0


@pytest.mark.asyncio
async def test_db_failure_returns_false_and_warns(caplog):
    class BrokenFactory:
        def __call__(self):
            raise RuntimeError("库挂了")

    with caplog.at_level("WARNING"):
        ok = await record_low_confidence(
            raw_question="问题",
            source="self_check",
            reason=None,
            conversation_id=None,
            session_factory=BrokenFactory(),
        )

    assert ok is False
    assert "入池失败" in caplog.text


class _FakeSessionCtx:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, *args):
        return False


class _FakeFactory:
    def __call__(self):
        return _FakeSessionCtx()


@pytest.mark.asyncio
async def test_timeout_returns_false(monkeypatch):
    async def slow_insert(*args, **kwargs):
        await asyncio.sleep(1)

    monkeypatch.setattr(low_confidence, "insert_low_confidence", slow_insert)
    monkeypatch.setattr(settings, "rag_pool_timeout_seconds", 0.01)

    ok = await record_low_confidence(
        raw_question="问题",
        source="self_check",
        reason=None,
        conversation_id=None,
        session_factory=_FakeFactory(),
    )

    assert ok is False


def test_does_not_import_tools():
    source = Path(low_confidence.__file__).read_text(encoding="utf-8")
    assert "app.tools" not in source


@pytest.mark.asyncio
async def test_user_feedback_allowed_and_snapshot_saved(sqlite_session_factory):
    snap = [
        {
            "chunk_id": 3,
            "section_path": "配送与运费",
            "question": "邮费怎么算",
            "answer": "满 99 包邮",
            "score": 0.2,
            "rerank_score": 0.3,
        }
    ]
    ok = await record_low_confidence(
        raw_question="能便宜点吗",
        source="user_feedback",
        reason="用户反馈未解决（👎）",
        conversation_id=None,
        retrieved_chunks=snap,
        session_factory=sqlite_session_factory,
    )
    assert ok is True
    async with sqlite_session_factory() as session:
        row = await session.scalar(select(LowConfidenceQuestion))
    assert row.source == "user_feedback"
    assert row.retrieved_chunks == snap


@pytest.mark.asyncio
async def test_snapshot_write_failure_returns_false(caplog):
    class BrokenFactory:
        def __call__(self):
            raise RuntimeError("库挂了")

    with caplog.at_level("WARNING"):
        ok = await record_low_confidence(
            raw_question="问题",
            source="user_feedback",
            reason="用户反馈未解决（👎）",
            conversation_id=None,
            retrieved_chunks=[{"chunk_id": 1}],
            session_factory=BrokenFactory(),
        )
    assert ok is False
    assert "入池失败" in caplog.text
