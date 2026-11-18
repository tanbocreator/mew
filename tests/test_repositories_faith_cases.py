"""编造个案台账仓储：首插默认、重复累计、复发退回、按题号读取。

upsert 的核心不是「插入或更新」，而是**复发**：一题上次标了「已解决」，
这次又编了，状态必须退回「未解决」、处置说明清空，但 `resolved_at`
要留着——否则台账看不出这是复发。
"""

from datetime import datetime

import pytest
from sqlalchemy import select

from app.models import FaithCase
from app.repositories.faith_cases import (
    count_faith_cases,
    list_faith_cases,
    upsert_faith_case,
)


def _citations(n: int = 1) -> list[dict]:
    return [
        {
            "n": i + 1,
            "chunk_id": 10 + i,
            "section_path": "配送与运费 > 运费标准",
            "question": "运费标准",
            "answer": "满 99 元免运费",
        }
        for i in range(n)
    ]


async def _upsert(session, *, eval_id: str = "A01", **overrides) -> None:
    payload = {
        "eval_id": eval_id,
        "bucket": "A_policy",
        "query": "邮费怎么算",
        "strategy": "hybrid_rerank",
        "answer": "满 99 元免运费。",
        "reason": "证据只写了 10 元，没写 99 元。",
        "citations": _citations(),
        "judge_model": "test-judge",
    }
    payload.update(overrides)
    await upsert_faith_case(session, **payload)


async def _get(factory, eval_id: str = "A01") -> FaithCase:
    async with factory() as s:
        row = await s.scalar(select(FaithCase).where(FaithCase.eval_id == eval_id))
        assert row is not None
        return row


@pytest.mark.asyncio
async def test_first_insert_defaults(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as s:
        await _upsert(s)

    row = await _get(sqlite_session_factory)
    assert row.seen_count == 1
    assert row.status == "未解决"
    assert row.first_seen_at is not None
    assert row.last_seen_at is not None
    assert row.citations == _citations()
    assert row.resolution is None
    assert row.resolved_at is None


@pytest.mark.asyncio
async def test_repeat_upsert_increments_and_updates(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as s:
        await _upsert(s)
    first = await _get(sqlite_session_factory)

    async with sqlite_session_factory() as s:
        await _upsert(
            s,
            answer="满 199 元免运费。",
            reason="数字编错了。",
            strategy="hybrid",
            citations=_citations(2),
        )

    row = await _get(sqlite_session_factory)
    assert row.seen_count == 2
    assert row.answer == "满 199 元免运费。"
    assert row.reason == "数字编错了。"
    assert row.strategy == "hybrid"
    assert row.citations == _citations(2)
    assert row.first_seen_at == first.first_seen_at
    assert row.last_seen_at is not None


@pytest.mark.asyncio
async def test_reemergence_resets_status_but_keeps_resolved_at(
    sqlite_session_factory,
) -> None:
    async with sqlite_session_factory() as s:
        await _upsert(s)

    resolved_at = datetime(2026, 10, 30, 12, 0, 0)
    async with sqlite_session_factory() as s:
        row = await s.scalar(select(FaithCase).where(FaithCase.eval_id == "A01"))
        assert row is not None
        row.status = "已解决"
        row.resolution = "已补充运费标准章节"
        row.resolved_at = resolved_at
        await s.commit()

    async with sqlite_session_factory() as s:
        await _upsert(s, answer="又编了一版。", reason="复发。")

    row = await _get(sqlite_session_factory)
    assert row.seen_count == 2
    assert row.status == "未解决"
    assert row.resolution is None
    assert row.resolved_at == resolved_at
    assert row.answer == "又编了一版。"


@pytest.mark.asyncio
async def test_list_by_eval_ids(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as s:
        await _upsert(s, eval_id="A01")
        await _upsert(s, eval_id="A02", query="买多少钱包邮")
        assert await count_faith_cases(s) == 2

        only_a01 = await list_faith_cases(s, eval_ids=["A01"])
        assert [row.eval_id for row in only_a01] == ["A01"]

        everything = await list_faith_cases(s)
        assert [row.eval_id for row in everything] == ["A01", "A02"]
