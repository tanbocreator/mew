"""测试共用的假上游、SQLite 内存库与聊天入口夹具。

假模型吐的是**真实的 `AIMessageChunk`**，不是自造的哑对象——`.text` 在
`AIMessageChunk` 上不是简单字段（`content` 可以是字符串或 content blocks
列表），用真类型才能保证被测代码的取文本方式与接真模型时一致。

ch02 起聊天入口接了真库。这里的接法是**真 SQLite + 真仓储**，只有模型与写队列
是注入的：把仓储也换成假的，测的就成了测试自己编的那套 SQL 语义，而"按 id
正序""取最近 N 条"这些正是最该被真库验的部分。仓储的真库口径另有一组
`test_repositories_*.py` 覆盖。
"""

import httpx
import pytest
import pytest_asyncio
from langchain_core.messages import AIMessageChunk
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.db import Base, get_session
from app.llm import get_chat_model
from app.main import app
from app.memory import SessionStore, get_session_store
from app.models import Conversation, Message
from app.routers.chat import get_write_queue
from app.write_queue import WriteQueue


class FakeChatModel:
    """按预置 token 列表流式吐字；记录收到的消息供断言。"""

    def __init__(self, tokens=("您", "好"), error: Exception | None = None):
        self.tokens = tokens
        self.error = error
        self.received = []

    async def astream(self, messages, **kwargs):
        self.received.append(messages)
        for t in self.tokens:
            yield AIMessageChunk(content=t)
        if self.error:
            raise self.error


@pytest.fixture
def fake_model():
    return FakeChatModel()


@pytest.fixture
def store():
    # 默认值写死在测试里，与 settings 隔离，本机 .env 改动不会串味
    return SessionStore(max_sessions=1000, ttl_seconds=3600)


# ── SQLite 内存库（只用于单测，真库的表由 sql/01_schema.sql 建好）──
# :memory: 必须配 StaticPool：默认池子每开一条新连接就是一个全新的空库，
# 建完表换条连接就找不到表。StaticPool 让所有 session 共享同一条连接、
# 同一个内存库。生产代码永不建表——create_all 只出现在这个夹具里。


@pytest_asyncio.fixture
async def sqlite_engine() -> AsyncEngine:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def sqlite_session_factory(
    sqlite_engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    # expire_on_commit=False 与生产工厂（app/db.py）保持一致
    return async_sessionmaker(sqlite_engine, expire_on_commit=False)


@pytest_asyncio.fixture
async def sqlite_session(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield session


@pytest_asyncio.fixture
async def write_queue(sqlite_session_factory):
    """真的写队列，只是接在 SQLite 上。

    断言前必须 `flush()` 收敛再读库：`enqueue` 是同步非阻塞的，投完之后
    worker 什么时候落库**不确定**，读早了就是一条偶发红的测试。
    """
    queue = WriteQueue(sqlite_session_factory, maxsize=100)
    queue.start()
    yield queue
    await queue.drain()


async def flush(queue: WriteQueue) -> None:
    """把已入队的东西落库，且队列还能接着用。

    `drain()` 是终止态（投哨兵 + 等 worker 退出），`start()` 是幂等的重启，
    两下一拼就是一次"排空到某个确定时刻"。生产代码不该这么用——请求收尾只能
    `enqueue`，drain 留给进程关停；这里这么用，是为了让断言落在**库里的行**上，
    而不是去赌一个不确定的时刻。
    """
    await queue.drain()
    queue.start()


async def message_rows(factory) -> list[tuple[str, str | None]]:
    """整库的 `(role, content)`，按 id 正序。

    每条测试拿到的都是一只全新的内存库，所以"整库"就是"这次测试写进去的"，
    不必先去找 conversation_id。
    """
    async with factory() as session:
        result = await session.scalars(select(Message).order_by(Message.id))
        return [(m.role, m.content) for m in result]


async def conversation_count(factory) -> int:
    async with factory() as session:
        return await session.scalar(select(func.count()).select_from(Conversation))


@pytest_asyncio.fixture
async def client(fake_model, store, sqlite_session_factory, write_queue):
    """走真 ASGI 应用、真 SQLite、真仓储，只注入模型与写队列。

    用 `httpx.AsyncClient` 而不是 `TestClient`：后者把应用跑在自己的线程和
    自己的事件循环里，而 SQLite 引擎和测试在同一个循环上——aiosqlite 的连接
    绑在创建它的循环上，跨循环用就是挂死或乱码，两者拼不起来。

    代价是 `ASGITransport` **不跑 lifespan**，`app.state.write_queue` 因此
    根本不存在，`get_write_queue` 必须 override（这里就是）。lifespan 的
    起停本身另用真进程验，见 Task 5 Step 6 的 `--reload` 实测。
    """

    async def session_override():
        async with sqlite_session_factory() as session:
            yield session

    app.dependency_overrides[get_chat_model] = lambda: fake_model
    app.dependency_overrides[get_session_store] = lambda: store
    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_write_queue] = lambda: write_queue

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
