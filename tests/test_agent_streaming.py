"""图事件 → SSE、工具轨迹入队、断连与 lifespan 关闭顺序。"""

from contextlib import asynccontextmanager
from dataclasses import asdict

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from app.agent.graph import build_graph
from app.agent.state import Intent
from app.agent.streaming import TurnInput, stream_turn
from app.agent.understanding import QueryUnderstanding
from app.main import app
from app.models import Message
from app.prompts.intent import IntentClassification
from app.prompts.refund import ORDER_SELECT_REPLY
from app.prompts.workflow import CHITCHAT_REPLY, COMPLAINT_REPLY
from app.rag.gate import EvidenceDecision
from app.rag.retrieval import RetrievedChunk
from tests.agent_fakes import (
    ScriptedChatModel,
    call_chunks,
    make_deps,
    text_chunks,
)
from tests.conftest import flush, message_rows


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        score=0.9,
        rerank_score=0.8,
        category="配送与运费",
        questions="邮费是多少",
        answer="满 99 包邮",
        section_path="配送与运费 > 邮费",
        content_type="faq",
        is_key_clause=False,
    )


def _graph(model, **kwargs):
    return build_graph(make_deps(model=model, **kwargs), InMemorySaver())


def _turn(message: str) -> TurnInput:
    return TurnInput(
        conversation_id=1,
        session_id="s1",
        user_id="u1",
        user_message=message,
        turn_id="turn-1",
        seed_messages=[HumanMessage(message, id="h1")],
    )


async def _collect(graph, turn, queue) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    async for event in stream_turn(graph, turn, queue):
        events.append((event.event, event.data))
    return events


def test_turn_input_selected_order_id_defaults_to_none():
    assert _turn("hi").selected_order_id is None


def test_graph_input_includes_selected_order_id():
    from app.agent.streaming import _graph_input

    turn = _turn("hi")
    turn = TurnInput(**{**turn.__dict__, "selected_order_id": "SO1"})

    assert _graph_input(turn)["selected_order_id"] == "SO1"


@pytest.mark.asyncio
async def test_stream_forwards_order_select(write_queue):
    async def understand(question, history, *, selected_order_id=None):
        return QueryUnderstanding("我要退款", [], None, True)

    async def classify(question, history_ctx=None):
        return IntentClassification(intent=Intent.REFUND, confidence=0.9)

    graph = _graph(
        ScriptedChatModel([]),
        understand_query=understand,
        classify_intent=classify,
    )

    events = await _collect(graph, _turn("我要退款"), write_queue)
    names = [name for name, _ in events]

    assert "order_select" in names
    assert (
        "token",
        {"text": ORDER_SELECT_REPLY},
    ) in events


@pytest.mark.asyncio
async def test_stream_forwards_refund_form(write_queue):
    async def understand(question, history, *, selected_order_id=None):
        return QueryUnderstanding("订单 1001 能退吗", [], "1001", True)

    async def classify(question, history_ctx=None):
        return IntentClassification(intent=Intent.REFUND, confidence=0.9)

    async def expand(question, order):
        return [question]

    async def retrieve_multi(queries, plan):
        return [_chunk()]

    async def assess(question, hits, *, context=None):
        return EvidenceDecision(status="ok", reason="够", hits=[_chunk()])

    graph = _graph(
        ScriptedChatModel([text_chunks("按退货政策，这一单可以退。")]),
        understand_query=understand,
        classify_intent=classify,
        expand_queries=expand,
        retrieve_multi=retrieve_multi,
        assess=assess,
    )

    events = await _collect(graph, _turn("订单 1001 能退吗"), write_queue)
    names = [name for name, _ in events]

    assert "refund_form" in names
    form = [data for name, data in events if name == "refund_form"][0]
    assert form["order_id"] == "1001"
    assert form["reasons"]


@pytest.mark.asyncio
async def test_complaint_stream_has_token_actions_done(write_queue):
    graph = _graph(ScriptedChatModel([]))

    events = await _collect(graph, _turn("我要投诉"), write_queue)
    names = [name for name, _ in events]

    assert "token" in names
    assert ("token", {"text": COMPLAINT_REPLY}) in events
    actions = [data for name, data in events if name == "actions"][0]
    assert [item["id"] for item in actions["items"]] == [
        "transfer_human",
        "create_ticket",
    ]
    assert names[-1] == "done"


@pytest.mark.asyncio
async def test_chitchat_stream_has_exact_reply_and_no_tool_events(write_queue):
    graph = _graph(ScriptedChatModel([]))

    events = await _collect(graph, _turn("今天天气怎么样"), write_queue)
    names = [name for name, _ in events]

    assert ("token", {"text": CHITCHAT_REPLY}) in events
    assert "tool_start" not in names
    assert "tool_end" not in names
    assert names[-1] == "done"


@pytest.mark.asyncio
async def test_knowledge_stream_has_stage_events_and_citations(write_queue):
    async def retrieve(question: str, plan):
        return [_chunk()]

    async def assess(question: str, hits, *, context=None):
        return EvidenceDecision(status="ok", reason="够", hits=[_chunk()])

    graph = _graph(
        ScriptedChatModel([text_chunks("满 99 包邮")]),
        retrieve=retrieve,
        assess=assess,
    )

    events = await _collect(graph, _turn("这个型号支持快充吗"), write_queue)
    names = [name for name, _ in events]
    stages = [
        data["node"] for name, data in events if name == "stage"
    ]

    assert "retrieve_knowledge" in stages
    assert "confidence_gate" in stages
    assert "citations" in names
    citations = [data for name, data in events if name == "citations"][0]
    assert citations["items"][0]["n"] == 1
    assert names[-1] == "done"


@pytest.mark.asyncio
async def test_tool_round_enqueues_trace_before_citations(
    write_queue, sqlite_session_factory
):
    graph = _graph(
        ScriptedChatModel(
            [
                call_chunks(
                    ("query_order", '{"order_id": "1001"}', "c1")
                ),
                text_chunks("订单已发货"),
            ]
        )
    )

    events = await _collect(graph, _turn("订单 1001 的物流"), write_queue)
    names = [name for name, _ in events]

    assert "tool_start" in names and "tool_end" in names
    assert "tool_trace" not in names  # 内部事件不推给前端
    await flush(write_queue)
    rows = await message_rows(sqlite_session_factory)
    assert [role for role, _ in rows] == ["assistant", "tool", "assistant"]


@pytest.mark.asyncio
async def test_tool_trace_rows_are_paired(
    write_queue, sqlite_session_factory
):
    graph = _graph(
        ScriptedChatModel(
            [
                call_chunks(
                    ("query_order", '{"order_id": "1001"}', "c1")
                ),
                text_chunks("订单已发货"),
            ]
        )
    )

    await _collect(graph, _turn("订单 1001 的物流"), write_queue)
    await flush(write_queue)

    async with sqlite_session_factory() as session:
        rows = list(
            await session.scalars(select(Message).order_by(Message.id))
        )
    assert rows[0].tool_calls[0]["id"] == rows[1].tool_call_id


@pytest.mark.asyncio
async def test_error_mid_stream_yields_error_and_persists_partial(
    write_queue, sqlite_session_factory
):
    class BrokenModel:
        def bind_tools(self, tools, **kwargs):
            return self

        async def astream(self, messages, **kwargs):
            yield AIMessageChunk(content="半句")
            raise RuntimeError("上游断了")

    graph = _graph(BrokenModel())

    events = await _collect(graph, _turn("订单 1001 的物流"), write_queue)
    names = [name for name, _ in events]

    assert ("token", {"text": "半句"}) in events
    assert "error" in names
    assert "done" not in names
    await flush(write_queue)
    rows = await message_rows(sqlite_session_factory)
    assert rows[-1] == ("assistant", "半句")


@pytest.mark.asyncio
async def test_disconnect_finally_persists_partial(
    write_queue, sqlite_session_factory
):
    graph = _graph(
        ScriptedChatModel(
            [
                text_chunks("半句"),
                text_chunks("不应该走到这里"),
            ]
        )
    )
    generator = stream_turn(graph, _turn("订单 1001 的物流"), write_queue)

    first = await generator.__anext__()
    assert first.event in {"stage", "token"}
    # 一路读到 token 再掐断，模拟客户端在流中途断开
    while first.event != "token":
        first = await generator.__anext__()
    assert first.data == {"text": "半句"}

    await generator.aclose()
    await flush(write_queue)
    rows = await message_rows(sqlite_session_factory)
    assert ("assistant", "半句") in rows


@pytest.mark.asyncio
async def test_lifespan_closes_checkpointer_after_queue_drain(monkeypatch):
    order: list[str] = []

    class FakeQueue:
        def __init__(self, factory):
            pass

        def start(self):
            pass

        async def drain(self):
            order.append("drain")

    class FakeEngine:
        async def dispose(self):
            order.append("dispose")

    @asynccontextmanager
    async def fake_runtime():
        order.append("runtime")
        try:
            yield object()
        finally:
            order.append("runtime-close")

    async def fake_close():
        order.append("rag")

    monkeypatch.setattr("app.main.WriteQueue", FakeQueue)
    monkeypatch.setattr("app.main.engine", FakeEngine())
    monkeypatch.setattr("app.main.agent_runtime", fake_runtime)
    monkeypatch.setattr("app.main.close_rag_clients", fake_close)

    async with app.router.lifespan_context(app):
        pass

    assert order == [
        "runtime",
        "drain",
        "rag",
        "runtime-close",
        "dispose",
    ]
