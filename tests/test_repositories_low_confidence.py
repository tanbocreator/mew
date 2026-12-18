"""低置信度问题池仓储：插入、可空会话、source 白名单。

这张表是 ch09 数据飞轮的入口，本章只写不读；`source` 在仓储层先校验，
是因为 MySQL 的 ENUM 对未知值会截成空串或报错——两种都比一句
`ValueError` 难查。
"""

import pytest

from app.models import LowConfidenceQuestion
from app.repositories.conversations import create_conversation
from app.repositories.low_confidence import (
    count_low_confidence,
    insert_low_confidence,
)


@pytest.mark.asyncio
async def test_insert_with_conversation(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as s:
        cid = await create_conversation(s, user_id="u-lcq")
        row_id = await insert_low_confidence(
            s,
            conversation_id=cid,
            raw_question="支持货到付款吗",
            source="retrieval_low_conf",
            reason="hybrid_rerank 无命中",
        )
        assert row_id > 0
        assert await count_low_confidence(s) == 1

        row = await s.get(LowConfidenceQuestion, row_id)
        assert row is not None
        assert row.conversation_id == cid
        assert row.raw_question == "支持货到付款吗"
        assert row.source == "retrieval_low_conf"
        assert row.reason == "hybrid_rerank 无命中"
        assert row.created_at is not None


@pytest.mark.asyncio
async def test_insert_without_conversation(sqlite_session_factory) -> None:
    """评估脚本直调工具时没有会话，conversation_id 必须允许为空。"""
    async with sqlite_session_factory() as s:
        row_id = await insert_low_confidence(
            s,
            conversation_id=None,
            raw_question="你们老板是谁",
            source="self_check",
            reason="自评认为证据不支持",
        )
        row = await s.get(LowConfidenceQuestion, row_id)
        assert row is not None
        assert row.conversation_id is None
        assert row.source == "self_check"


@pytest.mark.asyncio
async def test_invalid_source_raises_before_writing(sqlite_session_factory) -> None:
    """未知来源在写库前就被拒。"""
    async with sqlite_session_factory() as s:
        with pytest.raises(ValueError):
            await insert_low_confidence(
                s,
                conversation_id=None,
                raw_question="x",
                source="bogus_source",
                reason=None,
            )
        assert await count_low_confidence(s) == 0


@pytest.mark.asyncio
async def test_insert_with_retrieved_chunks_json(sqlite_session_factory):
    snap = [
        {
            "chunk_id": 1,
            "section_path": None,
            "question": "q",
            "answer": "a",
            "score": 0.1,
            "rerank_score": 0.2,
        }
    ]
    async with sqlite_session_factory() as s:
        rid = await insert_low_confidence(
            s,
            conversation_id=None,
            raw_question="问题",
            source="self_check",
            reason="r",
            retrieved_chunks=snap,
        )
        row = await s.get(LowConfidenceQuestion, rid)
        assert row.retrieved_chunks == snap
        assert row.matched_review_id is None


@pytest.mark.asyncio
async def test_user_feedback_source_is_accepted(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as s:
        rid = await insert_low_confidence(
            s,
            conversation_id=None,
            raw_question="问题",
            source="user_feedback",
            reason="用户反馈未解决（👎）",
        )
        row = await s.get(LowConfidenceQuestion, rid)
        assert row is not None
        assert row.source == "user_feedback"
