"""Langfuse tracing 基础设施：未配置全 no-op、根 span metadata 合并、异常不外泄、图挂回调。"""

from contextlib import contextmanager, nullcontext

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph
from app.config import settings
from app.tracing import (
    get_langfuse_handler,
    trace_span,
    tracing_enabled,
    turn_trace,
    update_trace_metadata,
)
from tests.agent_fakes import make_deps


class FakeSpan:
    def __init__(self):
        self.updates = []
        self.fail_update = False

    def update(self, **kwargs):
        if self.fail_update:
            raise RuntimeError("span update 炸了")
        self.updates.append(kwargs)


class FakeClient:
    def __init__(self):
        self.created = []
        self.spans = []
        self.flushed = False

    def start_as_current_observation(self, **kwargs):
        span = FakeSpan()
        self.created.append(kwargs)
        self.spans.append(span)
        return nullcontext(span)

    def flush(self):
        self.flushed = True


class PropRecorder:
    def __init__(self, kwargs, log):
        self.kwargs = kwargs
        self.log = log

    def __enter__(self):
        self.log.append(("enter", self.kwargs))
        return None

    def __exit__(self, *exc):
        self.log.append(("exit", self.kwargs))
        return False


def _enable(monkeypatch, client=None):
    monkeypatch.setattr(settings, "langfuse_base_url", "http://lf.test")
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-lf-x")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-lf-x")
    log = []
    monkeypatch.setattr(
        "app.tracing.propagate_attributes",
        lambda **kwargs: PropRecorder(kwargs, log),
    )
    fake = client or FakeClient()
    monkeypatch.setattr("app.tracing._get_client", lambda: fake)
    return fake, log


def test_disabled_when_keys_missing(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_base_url", "")
    monkeypatch.setattr(settings, "langfuse_public_key", "")
    monkeypatch.setattr(settings, "langfuse_secret_key", "")

    assert tracing_enabled() is False
    assert get_langfuse_handler() is None
    with turn_trace(user_id="u1", conversation_id=1, turn_id="T", input="hi") as span:
        assert span is None
        update_trace_metadata(intent="商品咨询")
        with trace_span("retrieve", input={"q": "x"}) as handle:
            handle.update(output={"hits": []})


def test_turn_trace_updates_metadata_full_dict(monkeypatch):
    fake, log = _enable(monkeypatch)

    with turn_trace(
        user_id="u1", conversation_id=7, turn_id="T1", input={"user_message": "你好"}
    ) as span:
        assert span is not None
        update_trace_metadata(intent="商品咨询", intent_confidence=0.9)
        update_trace_metadata(gate_status="ok")

    assert log[0] == (
        "enter",
        {"user_id": "u1", "session_id": "7", "trace_name": "chat_turn"},
    )
    assert log[-1][0] == "exit"
    created = fake.created[0]
    assert created["as_type"] == "span"
    assert created["name"] == "chat_turn"
    assert created["input"] == {"user_message": "你好"}
    assert created["metadata"] == {"conversation_id": 7, "turn_id": "T1"}
    root_updates = fake.spans[0].updates
    assert root_updates[-1]["metadata"] == {
        "conversation_id": 7,
        "turn_id": "T1",
        "intent": "商品咨询",
        "intent_confidence": 0.9,
        "gate_status": "ok",
    }
    # 退出上下文后 ContextVar 已重置：再更新不碰假 span
    before = len(root_updates)
    update_trace_metadata(intent="其他")
    assert len(fake.spans[0].updates) == before


def test_trace_span_outside_turn_is_noop(monkeypatch):
    fake, _ = _enable(monkeypatch)
    with trace_span("retrieve", input={"q": "x"}) as handle:
        handle.update(output={"hits": []})
    assert fake.created == []


def test_trace_span_inside_turn_records_and_marks_error(monkeypatch):
    fake, _ = _enable(monkeypatch)

    with turn_trace(user_id="u1", conversation_id=1, turn_id="T1"):
        with trace_span("retrieve", input={"q": "邮费"}, metadata={"k": "v"}) as handle:
            handle.update(output=[{"chunk_id": 1}])
        with pytest.raises(RuntimeError):
            with trace_span("evidence_confidence", input={"scores": [0.1]}) as handle:
                handle.update(output={"score": 0.2})
                raise RuntimeError("算分炸了")

    child_created = fake.created[1]
    assert child_created["name"] == "retrieve"
    assert child_created["input"] == {"q": "邮费"}
    assert child_created["metadata"] == {"k": "v"}
    retrieve_span = fake.spans[1]
    assert retrieve_span.updates[0] == {"output": [{"chunk_id": 1}]}
    error_span = fake.spans[2]
    assert error_span.updates[-1]["level"] == "ERROR"
    assert "算分炸了" in error_span.updates[-1]["status_message"]


def test_tracing_failure_does_not_leak(monkeypatch):
    _enable(monkeypatch, client=FakeClient())
    monkeypatch.setattr(
        "app.tracing._get_client",
        lambda: (_ for _ in ()).throw(RuntimeError("Langfuse 挂了")),
    )

    with turn_trace(user_id="u1", conversation_id=1, turn_id="T") as span:
        assert span is None
        update_trace_metadata(intent="商品咨询")
        with trace_span("retrieve", input={}) as handle:
            handle.update(output=[])


def test_span_update_failure_does_not_leak(monkeypatch):
    fake = FakeClient()
    _enable(monkeypatch, client=fake)

    with turn_trace(user_id="u1", conversation_id=1, turn_id="T"):
        # 让根 span 与子 span 的 update 都抛错
        for span in fake.spans:
            span.fail_update = True
        fake.spans[0].fail_update = True
        # 根 span 是 turn_trace 创建的第一个；把未来子 span 也设成失败
        original = fake.start_as_current_observation

        def failing(**kwargs):
            cm = original(**kwargs)
            new_span = fake.spans[-1]
            new_span.fail_update = True
            return cm

        monkeypatch.setattr(fake, "start_as_current_observation", failing)
        update_trace_metadata(intent="商品咨询")
        with trace_span("retrieve", input={}) as handle:
            handle.update(output=[])


def test_get_handler_and_build_graph_attach(monkeypatch):
    _enable(monkeypatch)
    sentinel = object()
    monkeypatch.setattr("app.tracing._make_handler", lambda: sentinel)

    assert get_langfuse_handler() is sentinel
    graph = build_graph(make_deps(), InMemorySaver())
    assert sentinel in (graph.config.get("callbacks") or [])

    monkeypatch.setattr("app.agent.graph.get_langfuse_handler", lambda: None)
    plain = build_graph(make_deps(), InMemorySaver())
    assert not ((plain.config or {}).get("callbacks") or [])


def test_flush_tracing_calls_client(monkeypatch):
    fake, _ = _enable(monkeypatch)
    from app.tracing import flush_tracing

    flush_tracing()
    assert fake.flushed is True


def test_get_handler_binds_explicit_client_before_handler_creation(monkeypatch):
    """真实 SDK 路径：settings 有 key 但 os.environ 没有时，handler 必须绑到显式配置的 client。"""
    monkeypatch.setattr(settings, "langfuse_base_url", "http://127.0.0.1:9")
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-lf-explicit")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-lf-explicit")
    monkeypatch.setattr("app.tracing._client", None)

    from app.tracing import _get_client

    handler = get_langfuse_handler()

    assert handler is not None
    client = _get_client()
    # SDK get_client() 会从已登记实例派生一个同资源的新对象，不要求同一实例，
    # 但必须共享真实 resources（修复前这里是 None -> NoOpTracer）。
    assert client._resources is not None
    assert handler._langfuse_client._resources is client._resources
