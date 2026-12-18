"""GET /api/eval/runs：升序趋势与 limit 校验。"""

import pytest
from fastapi import HTTPException

from app.repositories.eval_runs import insert_eval_run
from app.routers import eval_runs as eval_runs_router


@pytest.mark.asyncio
async def test_list_runs_returns_ascending_and_validates_limit(
    sqlite_session_factory,
):
    async with sqlite_session_factory() as s:
        ids = []
        for index in range(3):
            ids.append(
                await insert_eval_run(
                    s,
                    triggered_by="手动" if index % 2 else "定时",
                    dataset_size=40,
                    metrics={"recall_at_5": 0.5 + index * 0.1},
                )
            )

    async with sqlite_session_factory() as s:
        out = await eval_runs_router.list_runs(limit=10, session=s)
        with pytest.raises(HTTPException) as exc0:
            await eval_runs_router.list_runs(limit=0, session=s)
        with pytest.raises(HTTPException) as exc101:
            await eval_runs_router.list_runs(limit=101, session=s)
        latest_two = await eval_runs_router.list_runs(limit=2, session=s)

    runs = out["runs"]
    assert [r["id"] for r in runs] == ids
    assert runs[0]["triggered_by"] == "定时"
    assert runs[1]["triggered_by"] == "手动"
    assert runs[0]["dataset_size"] == 40
    assert runs[0]["metrics"] == {"recall_at_5": 0.5}
    assert isinstance(runs[0]["created_at"], str)
    assert [r["id"] for r in latest_two["runs"]] == ids[1:]
    assert exc0.value.status_code == 400
    assert exc101.value.status_code == 400


@pytest.mark.asyncio
async def test_list_runs_db_error_mapped_to_503(sqlite_session_factory, monkeypatch):
    from sqlalchemy.exc import SQLAlchemyError

    async def boom(*args, **kwargs):
        raise SQLAlchemyError("db down")

    monkeypatch.setattr("app.routers.eval_runs.list_eval_runs", boom)
    async with sqlite_session_factory() as s:
        with pytest.raises(HTTPException) as exc:
            await eval_runs_router.list_runs(limit=10, session=s)
    assert exc.value.status_code == 503
