"""评估定时器：先睡后跑、异常继续、stop 幂等。"""

import asyncio

import pytest

from app.eval_scheduler import EvalScheduler


@pytest.mark.asyncio
async def test_scheduler_runs_repeatedly_and_stops():
    calls = []
    reached_two = asyncio.Event()

    async def fake_round(triggered_by):
        calls.append(triggered_by)
        if len(calls) >= 2:
            reached_two.set()
        return None

    scheduler = EvalScheduler(
        interval_hours=24, run_round_fn=fake_round, interval_seconds=0.01
    )
    scheduler.start()
    await asyncio.wait_for(reached_two.wait(), timeout=2.0)
    await scheduler.stop()

    assert len(calls) >= 2
    assert set(calls) == {"定时"}
    assert scheduler._task is None
    await scheduler.stop()  # 幂等


@pytest.mark.asyncio
async def test_scheduler_survives_round_exception():
    calls = []
    reached_two = asyncio.Event()

    async def flaky_round(triggered_by):
        calls.append(triggered_by)
        if len(calls) == 1:
            raise RuntimeError("评估炸了")
        reached_two.set()
        return None

    scheduler = EvalScheduler(
        interval_hours=24, run_round_fn=flaky_round, interval_seconds=0.01
    )
    scheduler.start()
    try:
        await asyncio.wait_for(reached_two.wait(), timeout=2.0)
        assert len(calls) >= 2
        assert scheduler._task is not None and not scheduler._task.done()
    finally:
        await scheduler.stop()
