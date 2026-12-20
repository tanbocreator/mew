"""ch10 TopicClassification ORM 与主题归类仓储（SQLite 内存/文件库）。"""

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.models import TopicClassification
from app.repositories.low_confidence import insert_low_confidence
from app.repositories.topic_classifications import (
    count_unclassified,
    distribution,
    list_unclassified,
    upsert_classifications,
)
from app.topics.taxonomy import LABELS


async def _seed(factory, n=3):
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
async def test_orm_roundtrip_and_unique(sqlite_session_factory):
    (qid,) = await _seed(sqlite_session_factory, 1)
    async with sqlite_session_factory() as s:
        s.add(TopicClassification(question_id=qid, labels=["退换货", "尺码"]))
        await s.commit()
    async with sqlite_session_factory() as s:
        row = await s.scalar(select(TopicClassification))
        assert row.labels == ["退换货", "尺码"]
        assert row.classified_at is not None
        s.add(TopicClassification(question_id=qid, labels=["物流"]))
        with pytest.raises(IntegrityError):
            await s.commit()
        await s.rollback()


@pytest.mark.asyncio
async def test_list_unclassified_and_count(sqlite_session_factory):
    ids = await _seed(sqlite_session_factory, 3)
    async with sqlite_session_factory() as s:
        await upsert_classifications(s, [(ids[0], ["退换货"])])
    async with sqlite_session_factory() as s:
        pending = await list_unclassified(s)
        assert [row.id for row in pending] == ids[1:]
        assert await count_unclassified(s) == 2
    async with sqlite_session_factory() as s:
        limited = await list_unclassified(s, limit=1)
        assert [row.id for row in limited] == [ids[1]]


@pytest.mark.asyncio
async def test_upsert_idempotent_and_distribution(sqlite_session_factory):
    q1, q2, q3 = await _seed(sqlite_session_factory, 3)
    async with sqlite_session_factory() as s:
        assert await upsert_classifications(
            s, [(q1, ["退换货", "尺码"]), (q2, ["退换货"])]
        ) == 2
    async with sqlite_session_factory() as s:
        assert await upsert_classifications(s, [(q1, ["物流"])]) == 1
        assert await s.scalar(
            select(func.count()).select_from(TopicClassification)
        ) == 2
        row = await s.scalar(
            select(TopicClassification).where(TopicClassification.question_id == q1)
        )
        assert row.labels == ["物流"]
        data = await distribution(s)
        assert data["total_classified"] == 2
        assert data["unclassified"] == 1
        assert list(data["counts"]) == list(LABELS)
        assert data["counts"]["物流"] == 1
        assert data["counts"]["退换货"] == 1
        assert data["counts"]["尺码"] == 0
        assert sum(data["counts"].values()) == 2


@pytest.mark.asyncio
async def test_upsert_rejects_invalid_labels_without_writing(sqlite_session_factory):
    (q1,) = await _seed(sqlite_session_factory, 1)
    async with sqlite_session_factory() as s:
        with pytest.raises(ValueError):
            await upsert_classifications(s, [(q1, ["不存在"])])
        with pytest.raises(ValueError):
            await upsert_classifications(s, [(q1, ["其他", "退换货"])])
        assert await upsert_classifications(s, []) == 0
        assert await s.scalar(
            select(func.count()).select_from(TopicClassification)
        ) == 0
