"""后台摘要任务：非阻塞、成功原子落库、失败不挪锚点（ch07 spec §8）。"""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.context.summary import SummaryTaskManager
from app.models import Conversation
from app.repositories.conversations import create_conversation
from app.repositories.summaries import list_for_conversation


class FakeSummaryModel:
    def __init__(self, reply: str = "摘要", *, error: Exception | None = None):
        self.reply = reply
        self.error = error
        self.bound: dict = {}
        self.messages = None

    def bind(self, **kwargs):
        self.bound = kwargs
        return self

    async def ainvoke(self, messages):
        self.messages = messages
        if self.error is not None:
            raise self.error
        return AIMessage(self.reply)


async def _cid(factory) -> int:
    async with factory() as session:
        return await create_conversation(session, user_id="u1")


def _manager(factory, model, **overrides):
    opts = {
        "timeout": 5.0,
        "max_output_tokens": 300,
        "max_chars": 400,
    }
    opts.update(overrides)
    return SummaryTaskManager(factory, lambda: model, **opts)


async def _conv(factory, cid: int) -> Conversation:
    async with factory() as session:
        return await session.get(Conversation, cid)


@pytest.mark.asyncio
async def test_trigger_is_non_blocking_and_persists(sqlite_session_factory):
    cid = await _cid(sqlite_session_factory)
    started = asyncio.Event()
    release = asyncio.Event()

    class SlowModel:
        def bind(self, **kwargs):
            return self

        async def ainvoke(self, messages):
            started.set()
            await release.wait()
            return AIMessage("摘要")

    mgr = _manager(sqlite_session_factory, SlowModel(), timeout=20)

    assert mgr.trigger(
        conversation_id=cid,
        messages=[HumanMessage("订单 1001 退款")],
        from_msg_id=1,
        upto_msg_id=2,
    ) is True
    await asyncio.wait_for(started.wait(), timeout=1)
    # trigger 没等模型：同一会话在飞时再触发只 skip
    assert mgr.trigger(
        conversation_id=cid,
        messages=[HumanMessage("x")],
        from_msg_id=3,
        upto_msg_id=4,
        layer2_tokens=10,
        layer2_budget=5,
    ) is False

    release.set()
    await mgr.drain()

    conv = await _conv(sqlite_session_factory, cid)
    assert conv.summary == "第1段：摘要"
    assert conv.summary_upto_msg_id == 2


@pytest.mark.asyncio
async def test_success_writes_row_projection_and_anchor(sqlite_session_factory):
    cid = await _cid(sqlite_session_factory)
    model = FakeSummaryModel("用户报过订单 1001，要求退款")
    mgr = _manager(sqlite_session_factory, model)

    assert mgr.trigger(
        conversation_id=cid,
        messages=[HumanMessage("订单 1001 要退款")],
        from_msg_id=10,
        upto_msg_id=20,
        layer2_tokens=50,
        layer2_budget=10,
    )
    await mgr.drain()

    conv = await _conv(sqlite_session_factory, cid)
    assert conv.summary == "第1段：用户报过订单 1001，要求退款"
    assert conv.summary_upto_msg_id == 20
    async with sqlite_session_factory() as session:
        rows = await list_for_conversation(session, cid)
    assert [(r.seq, r.from_msg_id, r.upto_msg_id) for r in rows] == [
        (1, 10, 20)
    ]
    assert model.bound == {"max_tokens": 300}


@pytest.mark.asyncio
async def test_failure_does_not_write(sqlite_session_factory, caplog):
    cid = await _cid(sqlite_session_factory)
    mgr = _manager(
        sqlite_session_factory, FakeSummaryModel(error=RuntimeError("上游挂了"))
    )

    with caplog.at_level("WARNING", logger="app.context.summary"):
        assert mgr.trigger(
            conversation_id=cid,
            messages=[HumanMessage("订单 1001")],
            from_msg_id=1,
            upto_msg_id=2,
        )
        await mgr.drain()

    conv = await _conv(sqlite_session_factory, cid)
    assert conv.summary is None
    assert conv.summary_upto_msg_id is None
    async with sqlite_session_factory() as session:
        assert await list_for_conversation(session, cid) == []
    assert "summary fail" in caplog.text


@pytest.mark.asyncio
async def test_empty_summary_does_not_write(sqlite_session_factory, caplog):
    cid = await _cid(sqlite_session_factory)
    mgr = _manager(sqlite_session_factory, FakeSummaryModel("   "))

    with caplog.at_level("WARNING", logger="app.context.summary"):
        assert mgr.trigger(
            conversation_id=cid,
            messages=[HumanMessage("订单 1001")],
            from_msg_id=1,
            upto_msg_id=2,
        )
        await mgr.drain()

    conv = await _conv(sqlite_session_factory, cid)
    assert conv.summary is None
    assert "summary fail" in caplog.text


@pytest.mark.asyncio
async def test_max_chars_truncates(sqlite_session_factory):
    cid = await _cid(sqlite_session_factory)
    mgr = _manager(
        sqlite_session_factory, FakeSummaryModel("长" * 500), max_chars=20
    )

    assert mgr.trigger(
        conversation_id=cid,
        messages=[HumanMessage("订单 1001")],
        from_msg_id=1,
        upto_msg_id=2,
    )
    await mgr.drain()

    async with sqlite_session_factory() as session:
        rows = await list_for_conversation(session, cid)
    assert len(rows[0].content) <= 20
    assert rows[0].content.endswith("…")


@pytest.mark.asyncio
async def test_logs_trigger_start_and_done(sqlite_session_factory, caplog):
    cid = await _cid(sqlite_session_factory)
    mgr = _manager(sqlite_session_factory, FakeSummaryModel("摘要"))

    with caplog.at_level("INFO", logger="app.context.summary"):
        assert mgr.trigger(
            conversation_id=cid,
            messages=[HumanMessage("订单 1001")],
            from_msg_id=1,
            upto_msg_id=2,
            layer2_tokens=50,
            layer2_budget=10,
        )
        await mgr.drain()

    assert "summary trigger" in caplog.text
    assert "层2 约 50 token > 预算 10" in caplog.text
    assert "summary start" in caplog.text
    assert "summary done" in caplog.text
    assert "第1段" in caplog.text


@pytest.mark.asyncio
async def test_drain_cancels_slow_task(sqlite_session_factory, caplog):
    cid = await _cid(sqlite_session_factory)
    started = asyncio.Event()

    class HangingModel:
        def bind(self, **kwargs):
            return self

        async def ainvoke(self, messages):
            started.set()
            await asyncio.sleep(10)
            return AIMessage("摘要")

    mgr = _manager(sqlite_session_factory, HangingModel(), timeout=0.05)

    with caplog.at_level("WARNING", logger="app.context.summary"):
        assert mgr.trigger(
            conversation_id=cid,
            messages=[HumanMessage("订单 1001")],
            from_msg_id=1,
            upto_msg_id=2,
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        await mgr.drain()

    conv = await _conv(sqlite_session_factory, cid)
    assert conv.summary is None
    assert "summary fail" in caplog.text
