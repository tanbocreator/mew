"""`_turn_dep` 分层降级与摘要触发的集成（ch07 spec §7/§8）。"""

from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from app.main import app
from app.models import Conversation
from tests.conftest import sse_events


def _body(**overrides):
    body = {
        "session_id": "s1",
        "user_id": "u1",
        "message": "订单 1001 的物流到哪了",
    }
    body.update(overrides)
    return body


def _plan(**overrides):
    values = {
        "demoted": False,
        "overflow": False,
        "trigger_summary": False,
        "layer1_from_msg_id": None,
        "layer1_tokens_before": 10,
        "layer1_tokens": 10,
        "turns_moved": 0,
        "layer2_raw_messages": [],
        "layer2_tokens": 0,
        "summary_from_msg_id": None,
        "summary_upto_target": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


async def _conversation_id(client, session_id: str = "s1") -> int:
    resp = await client.post(
        "/api/chat", json=_body(session_id=session_id)
    )
    return [
        data for name, data in sse_events(resp.text) if name == "done"
    ][0]["conversation_id"]


@pytest.mark.asyncio
async def test_turn_dep_demotes_and_persists(
    monkeypatch, client, sqlite_session_factory
):
    cid = await _conversation_id(client)
    plan = _plan(demoted=True, layer1_from_msg_id=2, turns_moved=1)
    monkeypatch.setattr("app.routers.chat.plan_layers", lambda *a, **k: plan)

    resp = await client.post("/api/chat", json=_body())

    assert resp.status_code == 200
    async with sqlite_session_factory() as session:
        conv = await session.get(Conversation, cid)
        assert conv.layer1_from_msg_id == 2


@pytest.mark.asyncio
async def test_turn_dep_triggers_summary_with_batch(monkeypatch, client):
    calls: list[dict] = []

    class FakeManager:
        def trigger(self, **kwargs):
            calls.append(kwargs)
            return True

    from app.routers.chat import get_summary_manager

    app.dependency_overrides[get_summary_manager] = lambda: FakeManager()
    plan = _plan(
        trigger_summary=True,
        layer1_from_msg_id=2,
        layer2_raw_messages=[HumanMessage("旧问题")],
        layer2_tokens=50,
        summary_from_msg_id=1,
        summary_upto_target=2,
    )
    monkeypatch.setattr("app.routers.chat.plan_layers", lambda *a, **k: plan)

    resp = await client.post("/api/chat", json=_body(session_id="s2"))

    assert resp.status_code == 200
    assert calls[0]["from_msg_id"] == 1
    assert calls[0]["upto_msg_id"] == 2
    assert calls[0]["layer2_tokens"] == 50


@pytest.mark.asyncio
async def test_turn_dep_does_not_demote_when_plan_says_no(
    monkeypatch, client, sqlite_session_factory
):
    cid = await _conversation_id(client)
    monkeypatch.setattr(
        "app.routers.chat.plan_layers", lambda *a, **k: _plan()
    )

    resp = await client.post("/api/chat", json=_body())

    assert resp.status_code == 200
    async with sqlite_session_factory() as session:
        conv = await session.get(Conversation, cid)
        assert conv.layer1_from_msg_id is None


@pytest.mark.asyncio
async def test_turn_dep_does_not_trigger_when_plan_says_no(
    monkeypatch, client
):
    calls: list[dict] = []

    class FakeManager:
        def trigger(self, **kwargs):
            calls.append(kwargs)
            return False

    from app.routers.chat import get_summary_manager

    app.dependency_overrides[get_summary_manager] = lambda: FakeManager()
    monkeypatch.setattr(
        "app.routers.chat.plan_layers", lambda *a, **k: _plan()
    )

    resp = await client.post("/api/chat", json=_body(session_id="s3"))

    assert resp.status_code == 200
    assert calls == []


@pytest.mark.asyncio
async def test_turn_dep_logs_demote_and_overflow(monkeypatch, client, caplog):
    plan = _plan(
        demoted=True,
        overflow=True,
        layer1_from_msg_id=2,
        turns_moved=1,
        layer1_tokens_before=100,
        layer1_tokens=50,
    )
    monkeypatch.setattr("app.routers.chat.plan_layers", lambda *a, **k: plan)

    with caplog.at_level("INFO", logger="app.routers.chat"):
        resp = await client.post("/api/chat", json=_body(session_id="s4"))

    assert resp.status_code == 200
    assert "layer1_demote" in caplog.text
    assert "层1 降级 100→50" in caplog.text
    assert "layer1_overflow" in caplog.text
