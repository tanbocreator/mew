"""`app.main` 的 lifespan：进程级资源的起停（spec §4.5）。

值得一条测试的理由：队列里最后几条能不能落下去，全押在"关停分支真的跑了"上。
而 `--reload` 那条路实测在**无控制台的后台 shell 里根本走不到关停**
（见 dev-notes/ch02.md 的阶段 5 实测记录：uvicorn 在 Windows 上靠给子进程发
`CTRL_C_EVENT` 来重启，信号送不到就地卡死，旧进程一直拿着旧代码对外服务）。
所以这里用一个确定的入口直接驱动 lifespan，把"关停会 drain"这件事钉住，
不把这条底线押在一个连不连得上都不一定的信号上。

不经过 uvicorn：`app.router.lifespan_context` 就是 uvicorn 启动时走的同一个
上下文管理器，走它等于走了生产的起停路径。
"""

import pytest
from sqlalchemy import func, select

from app.config import settings
from app.main import app
from app.models import Message
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow


@pytest.fixture(autouse=True)
def _no_rag_lifecycle(monkeypatch):
    """lifespan 测试一律不碰真 Ollama / Milvus。

    真实预热与关闭由下面对应的三条用例单独钉；其余用例只关心
    写队列与引擎，别让启动顺手去连 192.168.172.130。
    """

    async def noop():
        return None

    monkeypatch.setattr("app.main.warmup_rag", noop)
    monkeypatch.setattr("app.main.close_rag_clients", noop)


async def _count_messages(factory, conversation_id: int) -> int:
    async with factory() as session:
        return await session.scalar(
            select(func.count())
            .select_from(Message)
            .where(Message.conversation_id == conversation_id)
        )


@pytest.mark.asyncio
async def test_shutdown_drains_pending_writes(
    monkeypatch, sqlite_session_factory
):
    """关停时队列里还没落库的那几条，一条都不能丢。

    队列的生产 session 工厂指向真库；这里换成本用例的 SQLite——顺带保证
    "队列往里写的库"和"用例读的库"是同一个，否则这条测试会永远绿。
    """
    monkeypatch.setattr("app.main.async_session_factory", sqlite_session_factory)

    async with app.router.lifespan_context(app):
        queue = app.state.write_queue
        async with sqlite_session_factory() as session:
            conversation_id = await create_conversation(session, user_id="u-lifespan")
        # 故意在关停**之前**投，且不等它落库——这正是进程被关掉时的真实状态
        queue.enqueue(
            [MessageRow(conversation_id, "assistant", "收工前最后一批", None, None)]
        )
    # 走出 with 时关停分支已经跑完

    assert await _count_messages(sqlite_session_factory, conversation_id) == 1


@pytest.mark.asyncio
async def test_shutdown_disposes_engine_even_if_drain_fails(monkeypatch):
    """drain 抛异常时 dispose 仍要执行。

    关停是连接池唯一的释放点。`await queue.drain()` 一旦抛出（worker 被取消、
    队列满且没人消费），紧跟着的 `engine.dispose()` 就被跳过——进程退出前
    连接还挂在库里，而这条路径平时没人看得到。
    """
    disposed: list[bool] = []

    class BrokenQueue:
        def __init__(self, factory):
            self.factory = factory

        def start(self):
            pass

        async def drain(self):
            raise RuntimeError("模拟 drain 失败")

    class FakeEngine:
        async def dispose(self):
            disposed.append(True)

    monkeypatch.setattr("app.main.WriteQueue", BrokenQueue)
    monkeypatch.setattr("app.main.engine", FakeEngine())

    with pytest.raises(RuntimeError):
        async with app.router.lifespan_context(app):
            pass

    assert disposed == [True]


@pytest.mark.asyncio
async def test_shutdown_drains_summary_before_engine(
    monkeypatch, sqlite_session_factory
):
    """ch07：摘要任务写完摘要前不能 dispose 引擎。"""
    order: list[str] = []

    class FakeSummaryManager:
        def __init__(self, *args, **kwargs):
            pass

        async def drain(self):
            order.append("summary")

    class FakeQueue:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        async def drain(self):
            order.append("queue")

    class FakeEngine:
        async def dispose(self):
            order.append("engine")

    async def noop():
        return None

    monkeypatch.setattr("app.main.SummaryTaskManager", FakeSummaryManager)
    monkeypatch.setattr("app.main.WriteQueue", FakeQueue)
    monkeypatch.setattr("app.main.engine", FakeEngine())
    monkeypatch.setattr("app.main.async_session_factory", sqlite_session_factory)
    monkeypatch.setattr("app.main.close_rag_clients", noop)

    async with app.router.lifespan_context(app):
        pass

    assert order.index("queue") < order.index("summary") < order.index("engine")


@pytest.mark.asyncio
async def test_lifespan_calls_warmup_and_close(monkeypatch, sqlite_session_factory):
    monkeypatch.setattr("app.main.async_session_factory", sqlite_session_factory)
    calls = []

    async def warm():
        calls.append("warm")

    async def close():
        calls.append("close")

    monkeypatch.setattr("app.main.warmup_rag", warm)
    monkeypatch.setattr("app.main.close_rag_clients", close)

    async with app.router.lifespan_context(app):
        pass

    assert calls == ["warm", "close"]


@pytest.mark.asyncio
async def test_warmup_failure_only_warns(monkeypatch, caplog):
    """预热失败不许让进程起不来：Ollama 没起时聊天仍应可用。"""
    from app.rag import lifecycle

    class BrokenEmbedder:
        async def warmup(self):
            raise RuntimeError("Ollama 没起")

    monkeypatch.setattr(lifecycle, "get_embedder", lambda: BrokenEmbedder())
    monkeypatch.setattr(lifecycle.settings, "embed_warmup", True)

    with caplog.at_level("WARNING"):
        await lifecycle.warmup_rag()

    assert "预热失败" in caplog.text


@pytest.mark.asyncio
async def test_warmup_loads_reranker_when_enabled(monkeypatch):
    from app.rag import lifecycle

    calls = []

    class FakeEmbedder:
        async def warmup(self):
            calls.append("embedder")

    monkeypatch.setattr(lifecycle, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(lifecycle.settings, "embed_warmup", True)
    monkeypatch.setattr(lifecycle, "get_reranker", lambda: calls.append("reranker"))
    monkeypatch.setattr(lifecycle.settings, "rerank_warmup", True)

    await lifecycle.warmup_rag()

    assert calls == ["embedder", "reranker"]


@pytest.mark.asyncio
async def test_warmup_reranker_failure_only_warns(monkeypatch, caplog):
    from app.rag import lifecycle

    class FakeEmbedder:
        async def warmup(self):
            pass

    def broken_reranker():
        raise RuntimeError("模型没下载")

    monkeypatch.setattr(lifecycle, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(lifecycle.settings, "embed_warmup", True)
    monkeypatch.setattr(lifecycle, "get_reranker", broken_reranker)
    monkeypatch.setattr(lifecycle.settings, "rerank_warmup", True)

    with caplog.at_level("WARNING"):
        await lifecycle.warmup_rag()

    assert "重排预热失败" in caplog.text


@pytest.mark.asyncio
async def test_close_order_is_milvus_then_embedder_then_reranker(monkeypatch):
    from app.rag import lifecycle

    calls = []

    async def close_store():
        calls.append("milvus")

    async def close_embedder():
        calls.append("embedder")

    def close_reranker():
        calls.append("reranker")

    monkeypatch.setattr(lifecycle, "close_vector_store", close_store)
    monkeypatch.setattr(lifecycle, "close_embedder", close_embedder)
    monkeypatch.setattr(lifecycle, "close_reranker", close_reranker)
    await lifecycle.close_rag_clients()
    assert calls == ["milvus", "embedder", "reranker"]


@pytest.mark.asyncio
async def test_close_continues_after_milvus_failure(monkeypatch):
    from app.rag import lifecycle

    calls = []

    async def fail_store():
        calls.append("milvus")
        raise RuntimeError("boom")

    async def close_embedder():
        calls.append("embedder")

    def close_reranker():
        calls.append("reranker")

    monkeypatch.setattr(lifecycle, "close_vector_store", fail_store)
    monkeypatch.setattr(lifecycle, "close_embedder", close_embedder)
    monkeypatch.setattr(lifecycle, "close_reranker", close_reranker)
    await lifecycle.close_rag_clients()
    assert calls == ["milvus", "embedder", "reranker"]


@pytest.mark.asyncio
async def test_shutdown_flushes_tracing_before_dispose(
    monkeypatch, sqlite_session_factory
):
    order: list[str] = []

    class FakeQueue:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        async def drain(self):
            pass

    class FakeEngine:
        async def dispose(self):
            order.append("engine")

    async def noop():
        return None

    monkeypatch.setattr("app.main.WriteQueue", FakeQueue)
    monkeypatch.setattr("app.main.engine", FakeEngine())
    monkeypatch.setattr("app.main.async_session_factory", sqlite_session_factory)
    monkeypatch.setattr("app.main.close_rag_clients", noop)
    monkeypatch.setattr(
        "app.main.flush_tracing", lambda: order.append("flush")
    )

    async with app.router.lifespan_context(app):
        pass

    assert order == ["flush", "engine"]


@pytest.mark.asyncio
async def test_lifespan_starts_and_stops_flywheel_worker(monkeypatch):
    order: list[str] = []

    class FakeQueue:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        async def drain(self):
            pass

    class FakeEngine:
        async def dispose(self):
            order.append("engine")

    class FakeWorker:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            order.append("worker_init")

        def start(self):
            order.append("worker_start")

        async def stop(self):
            order.append("worker_stop")

    async def noop():
        return None

    monkeypatch.setattr("app.main.WriteQueue", FakeQueue)
    monkeypatch.setattr("app.main.engine", FakeEngine())
    monkeypatch.setattr("app.main.FlywheelWorker", FakeWorker, raising=False)
    monkeypatch.setattr("app.main.close_rag_clients", noop)
    monkeypatch.setattr(settings, "flywheel_enabled", True)

    async with app.router.lifespan_context(app):
        pass

    assert "worker_start" in order
    assert order.count("worker_stop") == 1
    assert order.index("worker_stop") < order.index("engine")


@pytest.mark.asyncio
async def test_lifespan_starts_and_stops_eval_scheduler(monkeypatch):
    order: list[str] = []

    class FakeQueue:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        async def drain(self):
            pass

    class FakeEngine:
        async def dispose(self):
            order.append("engine")

    class FakeScheduler:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs
            order.append("scheduler_init")

        def start(self):
            order.append("scheduler_start")

        async def stop(self):
            order.append("scheduler_stop")

    async def noop():
        return None

    monkeypatch.setattr("app.main.WriteQueue", FakeQueue)
    monkeypatch.setattr("app.main.engine", FakeEngine())
    monkeypatch.setattr("app.main.EvalScheduler", FakeScheduler, raising=False)
    monkeypatch.setattr("app.main.close_rag_clients", noop)
    monkeypatch.setattr(settings, "eval_schedule_enabled", True)

    async with app.router.lifespan_context(app):
        pass

    assert "scheduler_start" in order
    assert order.count("scheduler_stop") == 1
    assert order.index("scheduler_stop") < order.index("engine")
