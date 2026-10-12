import asyncio
import json

import pytest

from app.main import app
from app.routers.chat import _stream_reply
from tests.conftest import FakeChatModel


def _events(resp):
    """把 SSE 响应体解析成 [(event, data_dict), ...]。"""
    out = []
    for block in resp.text.strip().split("\n\n"):
        lines = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        out.append((lines.get("event"), json.loads(lines["data"])))
    return out


def test_streams_tokens_then_done(client):
    resp = client.post("/api/chat", json={"session_id": "s1", "message": "你好"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    evs = _events(resp)
    assert [e for e, _ in evs] == ["token", "token", "done"]
    assert [d["text"] for e, d in evs if e == "token"] == ["您", "好"]
    assert evs[-1][1]["session_id"] == "s1"


def test_writes_turn_back_to_session(client, store):
    client.post("/api/chat", json={"session_id": "s1", "message": "你好"})
    assert [m.content for m in store.history("s1")] == ["你好", "您好"]


def test_second_turn_sees_first_turn(client, fake_model, store):
    """验收标准 2：第二轮能续上第一轮上下文。"""
    client.post("/api/chat", json={"session_id": "s1", "message": "我要退货"})
    client.post("/api/chat", json={"session_id": "s1", "message": "尺码不对"})

    second = fake_model.received[-1]
    assert [m.content for m in second[1:-1]] == ["我要退货", "您好"]


def test_blank_message_returns_400(client):
    """spec §10：参数错误返 **400**（不是 FastAPI 默认的 422）。

    「请求在流开始前被拒」只有一种状态码，客户端的处理分支不必去区分
    400 和 422 这两件同一件事。
    """
    resp = client.post("/api/chat", json={"session_id": "s1", "message": ""})
    assert resp.status_code == 400


def test_overflow_returns_400_not_sse(client, monkeypatch):
    """spec §10：超预算必须是 400，不能是流里的 error 事件。

    只压 context_token_budget，min_keep_turns 保持默认的 2。
    空会话 + 3000 字消息 → 完整轮数为 0，达不到下限，且远超预算，
    正是 §6.2 规则 5「连下限都塞不进去」的情形。
    若把 min_keep_turns 也压成 0，「完整轮数 < 0」恒为假，本测试永远不会触发 400。
    """
    from app.config import settings

    monkeypatch.setattr(settings, "context_token_budget", 1)

    resp = client.post(
        "/api/chat", json={"session_id": "s1", "message": "长" * 3000}
    )
    assert resp.status_code == 400
    assert not resp.headers["content-type"].startswith("text/event-stream")


def test_empty_stream_still_emits_done(client, fake_model, store):
    """Review Focus #3：一个 chunk 都不吐也要正常收尾。

    且空回复不写回历史（spec §5.1 约定 3）——否则会留下一条与 user 配不上对的空气回复，
    下一轮裁减时会把它当成一条真实回复计入轮次。
    """
    fake_model.tokens = ()
    resp = client.post("/api/chat", json={"session_id": "s1", "message": "你好"})
    evs = _events(resp)
    assert evs[-1][0] == "done"
    assert store.history("s1") == []


# ── 客户端断连（spec §5.1 三条约束）──
# 用 CancelledError 直接驱动生成器：这正是实测中真实断连时抛出的异常
# （不是 GeneratorExit）。TestClient 无法在流中途断开，所以这里不走 HTTP。


@pytest.mark.asyncio
async def test_disconnect_after_partial_persists_what_user_saw(store):
    """断连时把 user + 已生成的部分回复写回。

    整个回合丢弃的话，用户刷新页面重发时看到的是自己的上一条消息出现了两次。
    """
    model = FakeChatModel(tokens=("您", "好"), error=asyncio.CancelledError())
    agen = _stream_reply(model, [], store, "s1", "你好")

    with pytest.raises(asyncio.CancelledError):
        async for _ in agen:
            pass

    assert [m.content for m in store.history("s1")] == ["你好", "您好"]


@pytest.mark.asyncio
async def test_disconnect_before_first_token_persists_nothing(store):
    """一个 token 都没发出就断连 → 不写。

    这条是上面那条的边界：不同路径、同一个判据（回复文本是否为空）。
    """
    model = FakeChatModel(tokens=(), error=asyncio.CancelledError())
    agen = _stream_reply(model, [], store, "s1", "你好")

    with pytest.raises(asyncio.CancelledError):
        async for _ in agen:
            pass

    assert store.history("s1") == []


def test_upstream_error_emits_error_and_persists_partial(client, fake_model, store):
    """Review Focus #2：上游中途异常 → 推 error，且已生成部分要落盘。"""
    fake_model.error = RuntimeError("上游 500")
    resp = client.post("/api/chat", json={"session_id": "s1", "message": "你好"})
    evs = _events(resp)
    assert evs[-1][0] == "error"
    assert "上游 500" in evs[-1][1]["message"]
    assert [m.content for m in store.history("s1")] == ["你好", "您好"]


def test_two_sessions_are_independent(client, store):
    client.post("/api/chat", json={"session_id": "a", "message": "甲"})
    client.post("/api/chat", json={"session_id": "b", "message": "乙"})
    assert store.history("a")[0].content == "甲"
    assert store.history("b")[0].content == "乙"
