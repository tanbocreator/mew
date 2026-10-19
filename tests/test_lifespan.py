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

from app.main import app
from app.models import Message
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow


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
