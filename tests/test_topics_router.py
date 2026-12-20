"""GET /api/topics/distribution：17 类顺序、ratio、空库与 503。"""

import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.repositories.low_confidence import insert_low_confidence
from app.repositories.topic_classifications import upsert_classifications
from app.topics.taxonomy import LABELS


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


@pytest.mark.asyncio
async def test_distribution_empty(client):
    resp = await client.get("/api/topics/distribution")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_classified"] == 0
    assert body["unclassified"] == 0
    assert [item["label"] for item in body["items"]] == list(LABELS)
    assert all(item["count"] == 0 for item in body["items"])
    assert all(item["ratio"] == 0.0 for item in body["items"])


@pytest.mark.asyncio
async def test_distribution_counts_and_ratio(client, sqlite_session_factory):
    q1, q2, _q3 = await _seed(sqlite_session_factory, 3)
    async with sqlite_session_factory() as s:
        await upsert_classifications(
            s, [(q1, ["退换货", "尺码"]), (q2, ["退换货"])]
        )
    resp = await client.get("/api/topics/distribution")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_classified"] == 2
    assert body["unclassified"] == 1
    items = {item["label"]: item for item in body["items"]}
    assert [item["label"] for item in body["items"]] == list(LABELS)
    assert items["退换货"]["count"] == 2
    assert items["退换货"]["ratio"] == 1.0
    assert items["尺码"]["count"] == 1
    assert items["尺码"]["ratio"] == 0.5
    assert items["物流"]["count"] == 0
    assert items["物流"]["ratio"] == 0.0


@pytest.mark.asyncio
async def test_distribution_db_error_503(client, monkeypatch):
    async def boom(*args, **kwargs):
        raise SQLAlchemyError("db down")

    monkeypatch.setattr("app.routers.topics.distribution", boom)
    resp = await client.get("/api/topics/distribution")
    assert resp.status_code == 503
    assert resp.json()["detail"] == "数据库暂时不可用，请稍后重试"
