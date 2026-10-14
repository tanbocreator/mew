"""测试共用的假上游与会话存储。

假模型吐的是**真实的 `AIMessageChunk`**，不是自造的哑对象——`.text` 在
`AIMessageChunk` 上不是简单字段（`content` 可以是字符串或 content blocks
列表），用真类型才能保证被测代码的取文本方式与接真模型时一致。
"""

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.db import Base
from app.llm import get_chat_model
from app.main import app
from app.memory import SessionStore, get_session_store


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
    return SessionStore(max_turns=50, max_sessions=1000, ttl_seconds=3600)


@pytest.fixture
def client(fake_model, store):
    app.dependency_overrides[get_chat_model] = lambda: fake_model
    app.dependency_overrides[get_session_store] = lambda: store
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


# ── ch02：SQLite 内存库（只用于单测，真库的表由 sql/01_schema.sql 建好）──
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
