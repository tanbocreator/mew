"""`POST /api/chat` 的编排、SSE 序列化与落库。

**走的全是生产代码路径**：真路由、真仓储、真 SQLite、真写队列。只有上游模型是
假的（吐的还是真 `AIMessageChunk`）。

一条纪律：**凡是断言库里有东西，读之前先 `flush(write_queue)`。**
`enqueue` 是同步非阻塞的，投完之后 worker 什么时候落库不确定——直接读库就是
一条时快时慢、偶发变红的测试。
"""

import asyncio
import json

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db import Base, get_session
from app.llm import get_chat_model
from app.main import app
from app.memory import get_session_store
from app.models import Conversation
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many
from app.routers.chat import _stream_reply, get_write_queue
from tests.conftest import (
    FakeChatModel,
    conversation_count,
    flush,
    message_rows,
)


@pytest_asyncio.fixture
async def sqlite_session_factory(tmp_path):
    """本模块统一用**文件库**，不用 conftest 那只 `:memory:` + StaticPool。

    StaticPool 是**一条连接**，而本模块有一条并发用例：两个请求各开一个
    session 会话，共用同一条 aiosqlite 连接会当场炸——实测表现为一个 200、
    一个 503（DB 错误被依赖阶段如实翻成了 503，见 `_turn_dep`）。
    生产上 MySQL 有连接池、每请求一条独占连接，文件库才是对的形状。

    文件落在 pytest 的 `tmp_path` 里，每条用例一只新库，隔离性不变。
    """
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'chat.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


def _events(resp):
    """把 SSE 响应体解析成 [(event, data_dict), ...]。"""
    out = []
    for block in resp.text.strip().split("\n\n"):
        lines = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        out.append((lines.get("event"), json.loads(lines["data"])))
    return out


def _body(session_id="s1", message="你好", user_id="visitor-1") -> dict:
    return {"session_id": session_id, "user_id": user_id, "message": message}


# ── 基本链路 ──


@pytest.mark.asyncio
async def test_streams_tokens_then_done(client):
    resp = await client.post("/api/chat", json=_body())
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    evs = _events(resp)
    assert [e for e, _ in evs] == ["token", "token", "done"]
    assert [d["text"] for e, d in evs if e == "token"] == ["您", "好"]
    assert evs[-1][1]["session_id"] == "s1"


@pytest.mark.asyncio
async def test_persists_both_sides_of_the_turn(client, write_queue, sqlite_session_factory):
    """一轮问答两条都落库：user 在依赖阶段，assistant 走队列（spec §4.4）。"""
    await client.post("/api/chat", json=_body())
    await flush(write_queue)

    assert await message_rows(sqlite_session_factory) == [
        ("user", "你好"),
        ("assistant", "您好"),
    ]


@pytest.mark.asyncio
async def test_second_turn_sees_first_turn(client, fake_model, write_queue):
    """验收标准 2：第二轮能续上第一轮上下文——现在是从库里读回来的。"""
    await client.post("/api/chat", json=_body(message="我要退货"))
    await flush(write_queue)
    await client.post("/api/chat", json=_body(message="尺码不对"))

    second = fake_model.received[-1]
    assert [m.content for m in second[1:-1]] == ["我要退货", "您好"]


@pytest.mark.asyncio
async def test_first_round_creates_conversation_for_the_visitor(
    client, write_queue, sqlite_session_factory
):
    """首轮落一条 conversations，`user_id` 取请求体里的访客标识（spec §4.3）。"""
    await client.post("/api/chat", json=_body(user_id="visitor-42"))
    await flush(write_queue)

    async with sqlite_session_factory() as session:
        conv = await session.scalar(select(Conversation))
    assert conv.user_id == "visitor-42"
    assert conv.status == "进行中"


@pytest.mark.asyncio
async def test_second_turn_reuses_the_same_conversation(
    client, write_queue, sqlite_session_factory
):
    """映射命中就不该再建会话，否则每轮都开一条新的。"""
    await client.post("/api/chat", json=_body(message="一"))
    await flush(write_queue)
    await client.post("/api/chat", json=_body(message="二"))
    await flush(write_queue)

    assert await conversation_count(sqlite_session_factory) == 1
    assert await message_rows(sqlite_session_factory) == [
        ("user", "一"),
        ("assistant", "您好"),
        ("user", "二"),
        ("assistant", "您好"),
    ]


@pytest.mark.asyncio
async def test_two_sessions_are_independent(client, write_queue, sqlite_session_factory):
    await client.post("/api/chat", json=_body(session_id="a", message="甲"))
    await client.post("/api/chat", json=_body(session_id="b", message="乙"))
    await flush(write_queue)

    assert await conversation_count(sqlite_session_factory) == 2
    contents = sorted(c for _, c in await message_rows(sqlite_session_factory))
    assert contents == ["乙", "您好", "您好", "甲"]


# ── 参数错误（spec §10：一律 400，不是 FastAPI 默认的 422）──


@pytest.mark.asyncio
async def test_blank_message_returns_400(client):
    resp = await client.post("/api/chat", json=_body(message=""))
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_missing_user_id_returns_400(client):
    """spec §5.1：`user_id` 必填，不给"anonymous"之类的兜底默认值。

    漏传当场 400，而不是让每一行落库都写着 anonymous 却查不出原因。
    """
    body = _body()
    del body["user_id"]
    resp = await client.post("/api/chat", json=body)
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_overflow_returns_400_not_sse(
    client, monkeypatch, write_queue, sqlite_session_factory
):
    """spec §10：超预算必须是 400，不能是流里的 error 事件。

    只压 context_token_budget，min_keep_turns 保持默认的 2。
    空会话 + 3000 字消息 → 完整轮数为 0，达不到下限，且远超预算，
    正是 §6.2 规则 5「连下限都塞不进去」的情形。
    若把 min_keep_turns 也压成 0，「完整轮数 < 0」恒为假，本测试永远不会触发 400。
    """
    from app.config import settings

    monkeypatch.setattr(settings, "context_token_budget", 1)

    resp = await client.post("/api/chat", json=_body(message="长" * 3000))
    assert resp.status_code == 400
    assert not resp.headers["content-type"].startswith("text/event-stream")

    # 被拒的请求不该留下痕迹：user 消息写在裁剪**之后**（见 _turn_dep 的顺序），
    # 所以库里干干净净，重发时不会看到自己那条没打上游的消息。
    await flush(write_queue)
    assert await message_rows(sqlite_session_factory) == []


# ── 依赖阶段 DB 失败（spec §10：503，不静默降级）──


@pytest_asyncio.fixture
async def db_down_client(fake_model, store, write_queue, tmp_path):
    """把 `get_session` 指到一只打不开的库：任何一次查询都抛 OperationalError。

    不用假仓储：真引擎 + 真仓储在真驱动错误上跑一遍，才验得到"SQLAlchemyError
    被翻译成 503"这条路径真的接通了。路径里放一个**目录**当库文件，
    SQLite 必然打不开。
    """
    broken = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}")
    broken_factory = async_sessionmaker(broken, expire_on_commit=False)

    async def broken_override():
        async with broken_factory() as session:
            yield session

    app.dependency_overrides[get_session] = broken_override
    app.dependency_overrides[get_chat_model] = lambda: fake_model
    app.dependency_overrides[get_session_store] = lambda: store
    app.dependency_overrides[get_write_queue] = lambda: write_queue

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    await broken.dispose()
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_db_failure_in_dependency_phase_returns_503(db_down_client):
    resp = await db_down_client.post("/api/chat", json=_body())

    assert resp.status_code == 503
    # 响应体里一个 SSE 事件都不该有——尤其不能有 done。
    # 静默降级成"当没历史"继续聊，用户会以为客服记得，而它其实忘了。
    assert "event: done" not in resp.text
    assert "event: token" not in resp.text


# ── 并发同一个 session ──


@pytest.mark.asyncio
async def test_concurrent_same_session_persists_both_messages(
    client, write_queue, sqlite_session_factory
):
    """同一个 session_id 的两个请求同时进来：不崩，两条 user 消息都在。

    **会话条数刻意不钉死。** 映射查不到就建、建完再 set，两个请求都会在
    `store.set` 之前经过 `store.get`，所以实测稳定地各建一条（跑了 5 次都是 2）。
    但那是"当前这个 await 顺序"的性质，不是承诺——哪天把建会话挪个位置，
    条数就变成 1，而那是**改善**，不该让一条测试红给你看。
    会变的只有会话条数；不该变的是"用户说的话一条都没丢"。
    """
    replies = await asyncio.gather(
        client.post("/api/chat", json=_body(message="甲")),
        client.post("/api/chat", json=_body(message="乙")),
    )
    assert [r.status_code for r in replies] == [200, 200]

    await flush(write_queue)
    rows = await message_rows(sqlite_session_factory)
    assert sorted(c for r, c in rows if r == "user") == ["乙", "甲"]
    assert [r for r, _ in rows].count("assistant") == 2


# ── 空回复 / 中途出错 ──


@pytest.mark.asyncio
async def test_empty_stream_still_emits_done(client, fake_model, write_queue, sqlite_session_factory):
    """Review Focus #3：一个 chunk 都不吐也要正常收尾。

    空回复不落库（spec §5.1 约定 3）——否则会留下一条与 user 配不上对的空气回复，
    下一轮裁减时会把它当成一条真实回复计入轮次。user 那条是依赖阶段写的，留着。
    """
    fake_model.tokens = ()
    resp = await client.post("/api/chat", json=_body())
    assert _events(resp)[-1][0] == "done"

    await flush(write_queue)
    assert await message_rows(sqlite_session_factory) == [("user", "你好")]


@pytest.mark.asyncio
async def test_upstream_error_emits_error_and_persists_partial(
    client, fake_model, write_queue, sqlite_session_factory
):
    """Review Focus #2：上游中途异常 → 推 error，且已生成部分要落盘。"""
    fake_model.error = RuntimeError("上游 500")
    resp = await client.post("/api/chat", json=_body())
    evs = _events(resp)
    assert evs[-1][0] == "error"
    assert "上游 500" in evs[-1][1]["message"]

    await flush(write_queue)
    assert await message_rows(sqlite_session_factory) == [
        ("user", "你好"),
        ("assistant", "您好"),
    ]


# ── 客户端断连（spec §5.1 三条约束）──
# 用 CancelledError 直接驱动生成器：这正是实测中真实断连时抛出的异常
# （不是 GeneratorExit）。HTTP 客户端没法在流中途断开，所以这里不走 HTTP。
#
# 注意 ch02 起 `_stream_reply` 只负责 assistant 那一半——user 消息在依赖阶段
# 就落库了，所以下面的夹具先把那一行摆好。


async def _seed_turn(factory, message="你好") -> int:
    """建会话 + 写下 user 消息，模拟依赖阶段已经做完的事。"""
    async with factory() as session:
        conversation_id = await create_conversation(session, user_id="u-disconnect")
        await append_many(
            session, [MessageRow(conversation_id, "user", message, None, None)]
        )
    return conversation_id


@pytest.mark.asyncio
async def test_disconnect_after_partial_persists_what_user_saw(
    write_queue, sqlite_session_factory
):
    """断连时把已生成的部分回复写回。

    整个回合丢弃的话，用户刷新页面重发时看到的是自己上一条消息配着一个空回复。
    """
    conversation_id = await _seed_turn(sqlite_session_factory)
    model = FakeChatModel(tokens=("您", "好"), error=asyncio.CancelledError())

    agen = _stream_reply(model, [], conversation_id, write_queue, "s1")
    with pytest.raises(asyncio.CancelledError):
        async for _ in agen:
            pass

    await flush(write_queue)
    assert await message_rows(sqlite_session_factory) == [
        ("user", "你好"),
        ("assistant", "您好"),
    ]


@pytest.mark.asyncio
async def test_disconnect_before_first_token_persists_no_reply(
    write_queue, sqlite_session_factory
):
    """一个 token 都没发出就断连 → 不写回复。

    这条是上面那条的边界：不同路径、同一个判据（回复文本是否为空）。
    """
    conversation_id = await _seed_turn(sqlite_session_factory)
    model = FakeChatModel(tokens=(), error=asyncio.CancelledError())

    agen = _stream_reply(model, [], conversation_id, write_queue, "s1")
    with pytest.raises(asyncio.CancelledError):
        async for _ in agen:
            pass

    await flush(write_queue)
    assert await message_rows(sqlite_session_factory) == [("user", "你好")]
