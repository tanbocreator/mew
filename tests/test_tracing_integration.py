"""tracing 接入请求链路：意图 metadata、闸门 span、确认节点顺序、retrieval span、根 span 包裹。"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from app.agent.nodes import Nodes
from app.agent.streaming import TurnInput, stream_resume, stream_turn
from app.config import settings
from app.prompts.intent import Intent, IntentClassification
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk, Strategy, retrieve
from app.rag.vector_store import VectorHit
from tests.agent_fakes import make_deps


class RecordingSpanHandle:
    def __init__(self, log, name, kwargs):
        self.log = log
        self.name = name
        self.kwargs = kwargs
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)
        self.log.append(("update", self.name, kwargs))


def _install_metadata_and_span(monkeypatch):
    calls = {"metadata": [], "spans": []}

    def fake_metadata(**fields):
        calls["metadata"].append(fields)

    @contextmanager
    def fake_span(name, input=None, *, metadata=None):
        handle = RecordingSpanHandle([], name, {"input": input, "metadata": metadata})
        calls["spans"].append(
            {"name": name, "input": input, "metadata": metadata, "handle": handle}
        )
        yield handle

    monkeypatch.setattr("app.agent.nodes.update_trace_metadata", fake_metadata)
    monkeypatch.setattr("app.agent.nodes.trace_span", fake_span)
    return calls


def _chunk(chunk_id=1, rerank=0.9, answer="满 99 包邮") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=0.9,
        rerank_score=rerank,
        category="配送与运费",
        questions="邮费是多少",
        answer=answer,
        section_path="配送与运费 > 邮费",
        content_type="faq",
        is_key_clause=False,
    )


@pytest.mark.asyncio
async def test_classify_intent_writes_trace_metadata(monkeypatch):
    calls = _install_metadata_and_span(monkeypatch)

    async def classify(question, history_ctx=None):
        return IntentClassification(intent=Intent.PRODUCT, confidence=0.9)

    nodes = Nodes(make_deps(classify_intent=classify), emit=lambda e: None)
    await nodes.classify_intent({"user_message": "邮费怎么算"})

    assert calls["metadata"][-1] == {
        "intent": "商品咨询",
        "intent_confidence": 0.9,
    }


@pytest.mark.asyncio
async def test_classify_intent_fail_open_writes_other_metadata(monkeypatch):
    calls = _install_metadata_and_span(monkeypatch)

    async def classify(question, history_ctx=None):
        raise RuntimeError("意图模型挂了")

    nodes = Nodes(make_deps(classify_intent=classify), emit=lambda e: None)
    await nodes.classify_intent({"user_message": "邮费怎么算"})

    assert calls["metadata"][-1] == {"intent": "其他", "intent_confidence": 0.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rerank", "expect_gate"),
    [(0.1, "refused"), (0.9, "ok")],
)
async def test_confidence_gate_records_metadata_and_span(
    monkeypatch, rerank, expect_gate
):
    monkeypatch.setattr(settings, "evidence_confidence_threshold", 0.5)
    calls = _install_metadata_and_span(monkeypatch)

    async def record(**kwargs):
        return True

    nodes = Nodes(
        make_deps(record_low_confidence=record), emit=lambda e: None
    )
    await nodes.confidence_gate(
        {
            "resolved_query": "邮费是多少",
            "candidates": [
                {
                    "chunk_id": 1,
                    "score": 0.9,
                    "rerank_score": rerank,
                    "category": "配送与运费",
                    "questions": "邮费是多少",
                    "answer": "满 99 包邮",
                    "section_path": None,
                    "content_type": "faq",
                    "is_key_clause": False,
                }
            ],
            "turn_id": "t",
        }
    )

    meta = calls["metadata"][-1]
    assert meta["gate_status"] == expect_gate
    assert isinstance(meta["evidence_confidence"], float)
    assert calls["spans"][-1]["name"] == "evidence_confidence"
    assert calls["spans"][-1]["input"][0]["rerank_score"] == rerank
    output = calls["spans"][-1]["handle"].updates[-1]["output"]
    assert set(output) == {
        "score",
        "top1",
        "effective_count",
        "count_score",
        "margin",
        "threshold",
    }


@pytest.mark.asyncio
async def test_confirm_ticket_updates_metadata_after_interrupt(monkeypatch):
    events = []

    def fake_interrupt(payload):
        events.append("interrupt")
        return {"decision": "cancel"}

    def fake_metadata(**fields):
        events.append("metadata")
        events.append(fields)

    monkeypatch.setattr("app.agent.nodes.interrupt", fake_interrupt)
    monkeypatch.setattr("app.agent.nodes.update_trace_metadata", fake_metadata)
    monkeypatch.setattr(
        "app.agent.nodes.catalog",
        SimpleNamespace(
            get=lambda name: SimpleNamespace(
                permission="write", source="builtin"
            )
        ),
    )

    nodes = Nodes(make_deps(), emit=lambda e: None)
    await nodes.confirm_ticket(
        {
            "turn_id": "t",
            "conversation_id": 1,
            "intent": "退款退货",
            "intent_confidence": 0.8,
            "pending_write": {
                "calls": [
                    {
                        "id": "c1",
                        "name": "create_ticket",
                        "args": {"ticket_type": "售后", "description": "坏了"},
                    }
                ],
                "ai_message_id": "m1",
                "preamble": "",
            },
        }
    )

    assert events[0] == "interrupt"
    assert events[1] == "metadata"
    assert events[2] == {"intent": "退款退货", "intent_confidence": 0.8}


@pytest.mark.asyncio
async def test_retrieve_wraps_trace_span_with_truncated_answer(monkeypatch):
    @contextmanager
    def fake_span(name, input=None, *, metadata=None):
        handle = RecordingSpanHandle([], name, {"input": input})
        handle.kwargs["name"] = name
        yield handle

    monkeypatch.setattr("app.rag.retrieval.trace_span", fake_span)
    long_answer = "答" * 400
    hits_back = [_chunk(1, answer=long_answer), _chunk(2, answer="短答案")]

    async def fake_backfill(raw_hits, session_factory):
        return hits_back

    monkeypatch.setattr("app.rag.retrieval._backfill", fake_backfill)

    class FakeStore:
        async def bm25_search(self, query, *, limit, expr):
            return [VectorHit(id=1, score=0.9)]

    captured = []

    def capture_span(name, input=None, *, metadata=None):
        @contextmanager
        def cm():
            handle = RecordingSpanHandle([], name, {"input": input})
            captured.append({"name": name, "input": input, "handle": handle})
            yield handle

        return cm()

    monkeypatch.setattr("app.rag.retrieval.trace_span", capture_span)
    out = await retrieve(
        "邮费是多少",
        strategy=Strategy.BM25,
        top_k=2,
        category="配送与运费",
        plan=QueryPlan("邮费是多少", []),
        store=FakeStore(),
    )

    assert [h.chunk_id for h in out] == [1, 2]
    rec = captured[0]
    assert rec["name"] == "retrieve"
    assert rec["input"] == {
        "question": "邮费是多少",
        "strategy": "bm25",
        "top_k": 2,
        "category": "配送与运费",
    }
    output = rec["handle"].updates[-1]["output"]
    assert output[0]["chunk_id"] == 1
    assert len(output[0]["answer"]) == 300
    assert output[1]["answer"] == "短答案"
    assert set(output[0]) == {
        "chunk_id",
        "section_path",
        "question",
        "answer",
        "score",
        "rerank_score",
    }


class _RecordingTrace:
    def __init__(self, log):
        self.log = log

    @contextmanager
    def __call__(self, **kwargs):
        self.log.append(("enter", kwargs))
        yield "root-span"
        self.log.append("exit")


class _Queue:
    def __init__(self, log=None):
        self.log = log

    def enqueue(self, rows):
        if self.log is not None:
            self.log.append("enqueue")


class _EmptyGraph:
    def __init__(self, log):
        self.log = log

    async def astream(self, graph_input, config, **kwargs):
        self.log.append("astream")
        if False:
            yield None


@pytest.mark.asyncio
async def test_stream_turn_wraps_turn_trace(monkeypatch):
    log: list = []
    monkeypatch.setattr("app.agent.streaming.turn_trace", _RecordingTrace(log))
    turn = TurnInput(
        conversation_id=7,
        session_id="s1",
        user_id="u1",
        user_message="邮费怎么算",
        turn_id="turn-9",
        seed_messages=[],
    )
    events = []
    async for event in stream_turn(_EmptyGraph(log), turn, _Queue()):
        events.append((event.event, event.data))

    assert log == [
        (
            "enter",
            {
                "user_id": "u1",
                "conversation_id": 7,
                "turn_id": "turn-9",
                "input": {"user_message": "邮费怎么算"},
            },
        ),
        "astream",
        "exit",
    ]
    done = [data for name, data in events if name == "done"][0]
    assert done["turn_id"] == "turn-9"


@pytest.mark.asyncio
async def test_stream_resume_wraps_turn_trace(monkeypatch):
    log: list = []
    monkeypatch.setattr("app.agent.streaming.turn_trace", _RecordingTrace(log))
    events = []
    async for event in stream_resume(
        _EmptyGraph(log),
        7,
        "s1",
        "cancel",
        _Queue(),
        user_id="u1",
        turn_id="T-orig",
    ):
        events.append((event.event, event.data))

    assert log == [
        (
            "enter",
            {
                "user_id": "u1",
                "conversation_id": 7,
                "turn_id": "T-orig",
                "input": {"resume": "cancel"},
            },
        ),
        "astream",
        "exit",
    ]
    done = [data for name, data in events if name == "done"][0]
    assert done["turn_id"] == "T-orig"


@pytest.mark.asyncio
async def test_retrieve_multi_wraps_trace_span(monkeypatch):
    from app.rag import retrieval
    from app.rag.query_understanding import QueryPlan
    from app.rag.retrieval import retrieve_multi
    from app.rag.vector_store import VectorHit

    captured = []

    def capture_span(name, input=None, *, metadata=None):
        @contextmanager
        def cm():
            handle = RecordingSpanHandle([], name, {"input": input})
            captured.append({"name": name, "input": input, "handle": handle})
            yield handle

        return cm()

    monkeypatch.setattr("app.rag.retrieval.trace_span", capture_span)

    class FakeEmbedder:
        async def embed_query(self, text):
            return [0.1, 0.2]

    class FakeStore:
        async def hybrid_search(self, vector, bm25_text, **kwargs):
            return [VectorHit(id=1, score=0.9)]

    async def fake_backfill(raw_hits, session_factory):
        return [_chunk(1, answer="答" * 400)]

    async def fake_rerank(query, hits, limit, reranker):
        return list(hits[:limit])

    monkeypatch.setattr("app.rag.retrieval._backfill", fake_backfill)
    monkeypatch.setattr("app.rag.retrieval._rerank", fake_rerank)

    out = await retrieve_multi(
        ["q1", "q2"],
        plan=QueryPlan("q1", []),
        top_k=5,
        category="配送与运费",
        embedder=FakeEmbedder(),
        store=FakeStore(),
    )

    assert [h.chunk_id for h in out] == [1]
    rec = captured[0]
    assert rec["name"] == "retrieve"
    assert rec["input"]["queries"] == ["q1", "q2"]
    assert rec["input"]["strategy"] == "hybrid_rerank"
    assert rec["input"]["top_k"] == 5
    assert rec["input"]["category"] == "配送与运费"
    output = rec["handle"].updates[-1]["output"]
    assert output[0]["chunk_id"] == 1
    assert len(output[0]["answer"]) == 300


@pytest.mark.asyncio
async def test_gate_not_found_records_gate_status_metadata(monkeypatch):
    calls = _install_metadata_and_span(monkeypatch)

    async def record(**kwargs):
        return True

    nodes = Nodes(make_deps(record_low_confidence=record), emit=lambda e: None)
    await nodes.confidence_gate(
        {
            "resolved_query": "有以旧换新吗",
            "candidates": [],
            "turn_id": "t",
        }
    )

    assert calls["metadata"][-1] == {
        "gate_status": "not_found",
        "evidence_confidence": None,
    }


@pytest.mark.asyncio
async def test_resume_branch_records_pending_intent_metadata(monkeypatch):
    calls = _install_metadata_and_span(monkeypatch)

    async def understand(question, history_ctx, *, selected_order_id=None):
        from app.agent.understanding import QueryUnderstanding

        return QueryUnderstanding("订单 1001 能退吗", [], selected_order_id, True)

    nodes = Nodes(make_deps(understand_query=understand), emit=lambda e: None)
    await nodes.resolve_coreference(
        {
            "turn_id": "t",
            "user_message": "选好了",
            "messages": [HumanMessage("选好了", id="h1")],
            "awaiting_slot": "order_id",
            "selected_order_id": "1001",
            "pending_intent": "退款退货",
            "pending_query": "我要退款",
        }
    )

    assert calls["metadata"][-1] == {
        "intent": "退款退货",
        "intent_confidence": 1.0,
    }
