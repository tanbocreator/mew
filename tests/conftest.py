"""测试共用的假上游、SQLite 内存库与聊天入口夹具。

假模型吐的是**真实的 `AIMessageChunk`**，不是自造的哑对象——`.text` 在
`AIMessageChunk` 上不是简单字段（`content` 可以是字符串或 content blocks
列表），用真类型才能保证被测代码的取文本方式与接真模型时一致。

ch02 起聊天入口接了真库。这里的接法是**真 SQLite + 真仓储**，只有模型与写队列
是注入的：把仓储也换成假的，测的就成了测试自己编的那套 SQL 语义，而"按 id
正序""取最近 N 条"这些正是最该被真库验的部分。仓储的真库口径另有一组
`test_repositories_*.py` 覆盖。
"""

from contextlib import asynccontextmanager

import json

import httpx
import pytest
import pytest_asyncio
from langchain_core.messages import AIMessageChunk, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.agent.graph import build_graph
from app.db import Base, get_session
from app.llm import get_chat_model
from app.config import settings
from app.main import app
from app.memory import SessionStore, get_session_store, rows_to_langchain
from app.models import Conversation, Message
from app.repositories.messages import list_recent_after
from app.routers.chat import get_write_queue
from app.write_queue import WriteQueue
from tests.agent_fakes import AlwaysAnswerModel, make_deps


@pytest.fixture(autouse=True)
def _no_rag_lifecycle(monkeypatch):
    """全仓单测一律不碰真 Ollama / Milvus。

    `fastapi.testclient.TestClient(app)` 会**真的跑 lifespan**（`extract`
    路由的用例就是这么用的），而 ch03 的 lifespan 现在包含嵌入预热。
    不拦的话，每建一次 TestClient 都会去连一次 localhost:11434——单测
    因此变慢，且在「上游通不通」上变得依赖机器状态。
    RAG 生命周期的真实行为由 `tests/test_lifespan.py` 单独注入桩验证。
    """

    async def noop():
        return None

    monkeypatch.setattr("app.main.warmup_rag", noop)
    monkeypatch.setattr("app.main.close_rag_clients", noop)


@pytest.fixture(autouse=True)
def _no_real_catalog_refresh(monkeypatch, request):
    """单测不连 MCP 端口做每轮/启动刷新；catalog 自身测试加 marker。"""
    if request.node.get_closest_marker("real_catalog_refresh"):
        return
    from app.tools.catalog import catalog

    async def noop():
        return None

    monkeypatch.setattr(catalog, "refresh", noop)


@pytest.fixture(autouse=True)
def _no_real_tool_audit(monkeypatch, request):
    """单测不连真库写审计。

    `run_tool` / 引擎每条工具调用都会写审计；不拦的话，既有工具测试会
    每条调用都去连一次真 MySQL（2s 超时 + 网络依赖）。要验证真实
    `record_tool_audit` 行为的用例加 `@pytest.mark.real_tool_audit`。
    """
    if request.node.get_closest_marker("real_tool_audit"):
        return
    from app.tools import audit

    async def noop(**kwargs):
        return None

    monkeypatch.setattr(audit, "record_tool_audit", noop)


@pytest.fixture(autouse=True)
def _no_agent_lifecycle(monkeypatch):
    """`TestClient` 用例不落 `data/checkpoints.sqlite`、不碰真模型。

    `app.main` 的 lifespan 会建真实检查点与图；这里替换成 InMemorySaver +
    假模型。`raising=False` 是为了在 `app.main` 尚未导入 `agent_runtime`
    的中间状态也能安装 patch（实现该模块后即命中）。
    """
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_runtime():
        yield build_graph(
            make_deps(model=AlwaysAnswerModel("测试回答")), InMemorySaver()
        )

    monkeypatch.setattr(
        "app.main.agent_runtime", fake_runtime, raising=False
    )


class FakeChatModel:
    """按预置 token 列表流式吐字；记录收到的消息供断言。

    它**不是** `BaseChatModel` 的子类，只实现编排真正用到的那两个方法
    （`bind_tools` / `astream`）。假模型的职责是"吐真的 `AIMessageChunk`"，
    不是"冒充完整的 LangChain 模型"——后者会把测试绑到 LangChain 的
    内部接口上，升级一次就红一片，而红的都不是我们的代码。
    """

    def __init__(self, tokens=("您", "好"), error: Exception | None = None):
        self.tokens = tokens
        self.error = error
        self.received = []
        # 每次 bind_tools 记一笔：编排的"第二轮必须摘掉工具"（spec §7.3）
        # 是本章最硬的一条保证，而它只体现在"绑了几次、第几轮没绑"上。
        self.bindings: list[list] = []

    def bind_tools(self, tools, **kwargs):
        self.bindings.append(list(tools))
        return self

    async def astream(self, messages, **kwargs):
        self.received.append(messages)
        for t in self.tokens:
            yield AIMessageChunk(content=t)
        if self.error:
            raise self.error


class FakeToolModel(FakeChatModel):
    """会调工具的第二代假模型：第一轮吐工具调用，第二轮吐答案。

    按**收到的消息里有没有 `ToolMessage`** 决定自己在第几轮，而不是数
    `astream` 被调了几次——这样"第二轮确实带上了工具结果"也顺带被验了，
    而不是只验了"调了两次"。

    工具调用**按真上游的分片形状吐**（spec §12 条 2 实测）：`name` / `id`
    只出现在第一片，后续片子的 `name`/`id` 全是 `None`、`args` 是字符串
    碎片。编排放一起直接当完整调用用的话，这些测试就会红——那正是要钉的。
    """

    # 默认那一轮就调一次 query_order，args 12 个字符、按 4 个一片切开，
    # 保证分片是**多片**的——只有一片的话，累加逻辑写错也看不出来。
    DEFAULT_CALLS = (("query_order", '{"order_id": "1001"}', "call_abc"),)

    def __init__(
        self,
        tool_calls=DEFAULT_CALLS,
        preamble=(),
        answer=("您的订单", "已发货"),
        answer_error: Exception | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.tool_calls = tool_calls
        self.preamble = preamble
        self.answer = answer
        # 只在**第二轮**抛的异常。`error`（父类的）是第一轮抛的——断连测试
        # 要分别覆盖"工具还没跑就断了"和"工具跑完、第二轮吐字时断了"，
        # 而这两件事的落库后果完全不同。
        self.answer_error = answer_error

    def _first_round_chunks(self):
        for t in self.preamble:
            yield AIMessageChunk(content=t)
        if not self.tool_calls:
            # 没调工具 → 第一轮吐的就是最终回答（真实模型就是这样，
            # 这一轮只有一个 round）。
            for t in self.answer:
                yield AIMessageChunk(content=t)
            return
        for index, (name, args, call_id) in enumerate(self.tool_calls):
            pieces = [args[i : i + 4] for i in range(0, len(args), 4)] or [""]
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": name,
                        "args": pieces[0],
                        "id": call_id,
                        "index": index,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            for piece in pieces[1:]:
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": None,
                            "args": piece,
                            "id": None,
                            "index": index,
                            "type": "tool_call_chunk",
                        }
                    ],
                )

    async def astream(self, messages, **kwargs):
        self.received.append(messages)
        if any(isinstance(m, ToolMessage) for m in messages):
            for t in self.answer:
                yield AIMessageChunk(content=t)
            if self.answer_error:
                raise self.answer_error
        else:
            for chunk in self._first_round_chunks():
                yield chunk
            if self.error:
                raise self.error


@pytest.fixture
def fake_model():
    return FakeChatModel()


@pytest.fixture
def store():
    # 默认值写死在测试里，与 settings 隔离，本机 .env 改动不会串味
    return SessionStore(max_sessions=1000, ttl_seconds=3600)


# ── SQLite 测试库（只用于单测，真库的表由 sql/01_schema.sql 建好）──
# 用**每用例一个文件**而不是 :memory:+StaticPool：ch07 的写队列 worker 和
# 请求 session 会并发写/读，共享同一条 SQLite 连接时事务会互相踩，生产
# MySQL 是分开的连接。文件库让它们各拿各的连接，行为更接近生产。
# 生产代码永不建表——create_all 只出现在这个夹具里。


@pytest_asyncio.fixture
async def sqlite_engine(tmp_path) -> AsyncEngine:
    db_path = (tmp_path / "test.sqlite").as_posix()
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"timeout": 10},
    )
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


class FakeSummaryManager:
    """路由依赖默认值：不落库、不起任务，测试要断言时再覆盖。"""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def trigger(self, **kwargs) -> bool:
        self.calls.append(kwargs)
        return False

    async def drain(self) -> None:
        return None


@pytest_asyncio.fixture
async def _wired_client(store, sqlite_session_factory, write_queue):
    """给 `client` 夹具的接线：真应用 + 真 SQLite + 假模型 + InMemorySaver。

    `get_agent_graph` 必须 override：`ASGITransport` 不跑 lifespan，
    `app.state.agent_graph` 根本不存在。lifespan 的起停另用直接驱动
    `app.router.lifespan_context` 的用例验。
    """

    @asynccontextmanager
    async def _make(model):
        async def session_override():
            async with sqlite_session_factory() as session:
                yield session

        # 局部 import：模块未落盘前 conftest 仍能收集，测试文件本身报
        # ImportError 才是这一阶段的 red。
        from app.agent.runtime import get_agent_graph

        async def load_history(
            conversation_id, summary_upto, layer1_from, before_id
        ):
            async with sqlite_session_factory() as history_session:
                rows = await list_recent_after(
                    history_session,
                    conversation_id,
                    after_id=summary_upto,
                    before_id=before_id,
                    limit=settings.conversation_history_limit,
                )
            return rows_to_langchain(rows)

        graph = build_graph(
            make_deps(model=model, load_history=load_history),
            InMemorySaver(),
        )
        from app.routers.chat import get_summary_manager

        app.dependency_overrides[get_chat_model] = lambda: model
        app.dependency_overrides[get_session_store] = lambda: store
        app.dependency_overrides[get_session] = session_override
        app.dependency_overrides[get_write_queue] = lambda: write_queue
        app.dependency_overrides[get_agent_graph] = lambda: graph
        app.dependency_overrides[get_summary_manager] = (
            lambda: FakeSummaryManager()
        )
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as c:
                yield c
        finally:
            app.dependency_overrides.clear()

    return _make


@pytest_asyncio.fixture
async def client(_wired_client):
    """走真 ASGI 应用、真 SQLite、真仓储，只注入模型与写队列。

    用 `httpx.AsyncClient` 而不是 `TestClient`：后者把应用跑在自己的线程和
    自己的事件循环里，而 SQLite 引擎和测试在同一个循环上——aiosqlite 的连接
    绑在创建它的循环上，跨循环用就是挂死或乱码，两者拼不起来。
    """
    async with _wired_client(AlwaysAnswerModel()) as c:
        yield c


def sse_events(text: str) -> list[tuple[str, dict]]:
    """把 SSE 原始文本解成 `[(event, data), ...]`。

    走真 HTTP 响应体而不是直接驱动 `_stream_reply`：事件名、JSON 编码、
    帧间空行这几件事都发生在序列化那一层，只测生成器就漏掉了它们——
    而 ch01 踩过的"dict 被双重 JSON 编码"正是发生在那里。
    """
    events: list[tuple[str, dict]] = []
    name = None
    for line in text.splitlines():
        if line.startswith("event:"):
            name = line[len("event:") :].strip()
        elif line.startswith("data:"):
            events.append((name, json.loads(line[len("data:") :].strip())))
    return events


@pytest.fixture(autouse=True)
def _no_langfuse_tracing(monkeypatch):
    """单测默认关闭 Langfuse tracing；测试启用分支的用例自行 monkeypatch 覆盖。"""
    monkeypatch.setattr(settings, "langfuse_base_url", "")
    monkeypatch.setattr(settings, "langfuse_public_key", "")
    monkeypatch.setattr(settings, "langfuse_secret_key", "")


@pytest.fixture(autouse=True)
def _no_ch09_background(monkeypatch):
    """单测不启动飞轮 worker / 评估定时器；专门测启停的用例自行覆盖。"""
    monkeypatch.setattr(settings, "flywheel_enabled", False)
    monkeypatch.setattr(settings, "eval_schedule_enabled", False)


@pytest.fixture(autouse=True)
def _no_ch10_background(monkeypatch):
    """单测不启动主题分类 worker；专门测启停的用例自行覆盖。"""
    monkeypatch.setattr(settings, "topics_enabled", False)
