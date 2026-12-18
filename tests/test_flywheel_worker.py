"""飞轮后台 worker：启动轮询处理、单轮异常不退出、停止幂等。"""

import asyncio

import pytest
from sqlalchemy import select

from app.flywheel import FlywheelWorker
from app.models import ReviewQueue
from app.prompts.flywheel import GapNormalization
from app.repositories.low_confidence import insert_low_confidence


class FakeStructuredModel:
    def __init__(self, results):
        self.results = list(results)

    def with_structured_output(self, schema, method=None):
        return self

    async def ainvoke(self, messages):
        return self.results.pop(0)


async def _add_raw(factory, question="能货到付款吗"):
    async with factory() as session:
        return await insert_low_confidence(
            session,
            conversation_id=None,
            raw_question=question,
            source="self_check",
            reason=None,
        )


async def _wait_gaps(factory, expect: int, timeout: float = 3.0):
    async def _poll():
        while True:
            async with factory() as session:
                gaps = list(await session.scalars(select(ReviewQueue)))
            if len(gaps) >= expect:
                return gaps
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(_poll(), timeout=timeout)


@pytest.mark.asyncio
async def test_worker_processes_row_then_stops(sqlite_session_factory):
    await _add_raw(sqlite_session_factory)
    model = FakeStructuredModel(
        [GapNormalization(normalized_question="支持货到付款吗？", suggested_answer="暂不支持")]
    )
    worker = FlywheelWorker(
        sqlite_session_factory,
        lambda: model,
        poll_interval=0.01,
        batch_size=5,
        timeout=1.0,
    )
    worker.start()
    gaps = await _wait_gaps(sqlite_session_factory, 1)
    await worker.stop()

    assert len(gaps) == 1
    assert gaps[0].normalized_question == "支持货到付款吗？"
    assert worker._task is None
    await worker.stop()  # 幂等


@pytest.mark.asyncio
async def test_worker_survives_iteration_exception(monkeypatch):
    calls = 0

    async def flaky(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("第一轮炸了")
        return 0

    monkeypatch.setattr("app.flywheel.process_pending_once", flaky)
    worker = FlywheelWorker(
        session_factory=lambda: None,
        model_factory=lambda: None,
        poll_interval=0.01,
        batch_size=5,
        timeout=1.0,
    )
    worker.start()
    try:
        for _ in range(100):
            await asyncio.sleep(0.01)
            if calls >= 2:
                break
        assert calls >= 2
        assert worker._task is not None and not worker._task.done()
    finally:
        await worker.stop()
    assert worker._task is None
