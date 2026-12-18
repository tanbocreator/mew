"""eval_runs 仓储：一轮一行、触发方式中文枚举、趋势按时间正序。"""

import pytest

from app.repositories.eval_runs import insert_eval_run, list_eval_runs


@pytest.mark.asyncio
async def test_insert_eval_run_roundtrip(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        run_id = await insert_eval_run(
            s,
            triggered_by="手动",
            dataset_size=40,
            metrics={"recall_at_5": 0.8, "mrr_at_10": 0.7, "faithfulness": 0.9},
        )

    async with sqlite_session_factory() as s:
        rows = await list_eval_runs(s, limit=10)
    assert len(rows) == 1
    assert rows[0].id == run_id
    assert rows[0].triggered_by == "手动"
    assert rows[0].dataset_size == 40
    assert rows[0].metrics == {
        "recall_at_5": 0.8,
        "mrr_at_10": 0.7,
        "faithfulness": 0.9,
    }
    assert rows[0].created_at is not None


@pytest.mark.asyncio
async def test_list_eval_runs_returns_latest_n_in_ascending_order(
    sqlite_session_factory,
):
    async with sqlite_session_factory() as s:
        ids = []
        for index in range(3):
            ids.append(
                await insert_eval_run(
                    s,
                    triggered_by="定时",
                    dataset_size=40,
                    metrics={"recall_at_5": 0.5 + index * 0.1},
                )
            )

    async with sqlite_session_factory() as s:
        latest_two = await list_eval_runs(s, limit=2)
        everything = await list_eval_runs(s, limit=10)
    assert [r.id for r in latest_two] == [ids[1], ids[2]]
    assert [r.id for r in everything] == ids
