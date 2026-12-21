"""ch10 批处理 classify_pending 与 TopicWorker：门槛、失败不写库、下轮重试。"""

import asyncio

import pytest
from sqlalchemy import func, select

from app.models import TopicClassification
from app.repositories.low_confidence import insert_low_confidence
from app.topics.batch import classify_pending
from app.topics.client import TopicServiceError
from app.topics.worker import TopicWorker


class FakeClient:
    def __init__(self, results=None, error=None):
        self.calls: list[list[str]] = []
        self.results = results
        self.error = error

    async def classify(self, texts):
        self.calls.append(list(texts))
        if self.error is not None:
            raise self.error
        if self.results is not None:
            return self.results
        return [["退换货"] for _ in texts]


class FlakyClient(FakeClient):
    async def classify(self, texts):
        self.calls.append(list(texts))
        if len(self.calls) == 1:
            raise TopicServiceError("推理服务挂了")
        return [["退换货"] for _ in texts]


async def _seed(factory, n):
    ids = []
    async with factory() as s:
        for i in range(n):
            ids.append(
                await insert_low_confidence(
                    s,
                    conversation_id=None,
                    raw_question=f"问题{i}",
                    source="self_check",
                    reason=None,
                )
            )
    return ids


async def _count_rows(factory) -> int:
    async with factory() as s:
        return await s.scalar(
            select(func.count()).select_from(TopicClassification)
        )


@pytest.mark.asyncio
async def test_classify_pending_writes_batches(sqlite_session_factory):
    qids = await _seed(sqlite_session_factory, 3)
    fake = FakeClient()
    assert await classify_pending(sqlite_session_factory, fake, limit=2) == (2, 1)
    assert fake.calls == [["问题0", "问题1"]]
    assert await _count_rows(sqlite_session_factory) == 2
    assert await classify_pending(sqlite_session_factory, fake, limit=2) == (1, 0)
    assert fake.calls[-1] == ["问题2"]
    assert await classify_pending(sqlite_session_factory, fake, limit=2) == (0, 0)
    assert len(fake.calls) == 2
    async with sqlite_session_factory() as s:
        stored = list(
            await s.scalars(
                select(TopicClassification).order_by(TopicClassification.question_id)
            )
        )
    assert [row.question_id for row in stored] == qids
    assert all(row.labels == ["退换货"] for row in stored)


@pytest.mark.asyncio
async def test_classify_pending_service_error_writes_nothing(
    sqlite_session_factory,
):
    await _seed(sqlite_session_factory, 2)
    fake = FakeClient(error=TopicServiceError("挂了"))
    with pytest.raises(TopicServiceError):
        await classify_pending(sqlite_session_factory, fake, limit=2)
    assert await _count_rows(sqlite_session_factory) == 0


@pytest.mark.asyncio
async def test_classify_pending_invalid_labels_writes_nothing(
    sqlite_session_factory,
):
    await _seed(sqlite_session_factory, 2)
    fake = FakeClient(results=[["不存在"], ["不存在"]])
    with pytest.raises(ValueError):
        await classify_pending(sqlite_session_factory, fake, limit=2)
    assert await _count_rows(sqlite_session_factory) == 0


@pytest.mark.asyncio
async def test_classify_pending_count_mismatch_raises(sqlite_session_factory):
    await _seed(sqlite_session_factory, 2)
    fake = FakeClient(results=[["退换货"]])
    with pytest.raises(TopicServiceError):
        await classify_pending(sqlite_session_factory, fake, limit=2)
    assert await _count_rows(sqlite_session_factory) == 0


@pytest.mark.asyncio
async def test_worker_waits_below_threshold(sqlite_session_factory):
    await _seed(sqlite_session_factory, 2)
    fake = FakeClient()
    worker = TopicWorker(
        sqlite_session_factory,
        lambda: fake,
        poll_interval=0.01,
        batch_min_size=3,
        batch_size=5,
    )
    worker.start()
    await asyncio.sleep(0.08)
    await worker.stop()
    assert fake.calls == []
    assert worker._task is None
    await worker.stop()  # 幂等


@pytest.mark.asyncio
async def test_worker_survives_service_failure_and_retries(sqlite_session_factory):
    await _seed(sqlite_session_factory, 3)
    fake = FlakyClient()
    worker = TopicWorker(
        sqlite_session_factory,
        lambda: fake,
        poll_interval=0.01,
        batch_min_size=3,
        batch_size=5,
    )
    worker.start()
    try:
        async def _wait():
            while await _count_rows(sqlite_session_factory) < 3:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(_wait(), timeout=3.0)
    finally:
        await worker.stop()
    assert await _count_rows(sqlite_session_factory) == 3
    assert len(fake.calls) >= 2
    assert worker._task is None


@pytest.mark.asyncio
async def test_classify_all_pending_loops_batches(sqlite_session_factory):
    from app.topics.batch import classify_all_pending

    await _seed(sqlite_session_factory, 5)
    fake = FakeClient()
    assert await classify_all_pending(
        sqlite_session_factory, fake, batch_size=2
    ) == (5, 0)
    assert [len(call) for call in fake.calls] == [2, 2, 1]
    assert await _count_rows(sqlite_session_factory) == 5


@pytest.mark.asyncio
async def test_classify_pending_sanitizes_overlong_and_empty_rows(
    sqlite_session_factory,
):
    async with sqlite_session_factory() as s:
        long_id = await insert_low_confidence(
            s,
            conversation_id=None,
            raw_question="x" * 600,
            source="self_check",
            reason=None,
        )
        empty_id = await insert_low_confidence(
            s,
            conversation_id=None,
            raw_question="\u200b",
            source="self_check",
            reason=None,
        )
    fake = FakeClient()
    assert await classify_pending(
        sqlite_session_factory, fake, limit=5
    ) == (2, 0)
    assert fake.calls == [["x" * 512]]
    assert await _count_rows(sqlite_session_factory) == 2
    async with sqlite_session_factory() as s:
        rows = {
            row.question_id: row.labels
            for row in await s.scalars(select(TopicClassification))
        }
    assert rows == {long_id: ["退换货"], empty_id: ["其他"]}


@pytest.mark.asyncio
async def test_classify_pending_clamps_limit_to_service_max(sqlite_session_factory):
    await _seed(sqlite_session_factory, 70)
    fake = FakeClient()
    written, remaining = await classify_pending(
        sqlite_session_factory, fake, limit=100
    )
    assert written == 64
    assert remaining == 6
    assert len(fake.calls[0]) == 64
