"""WriteQueue：SSE 生成器不再 await 之后，消息还能落库的那条路（spec §4.5）。

不打真上游、不连真库：队列唯一的外部依赖是一个 session 工厂，夹具给的
SQLite 工厂与生产工厂同构（`expire_on_commit=False`），走的全是生产代码路径。

两条测试纪律：
1. **不用 `sleep` 等落库**——靠 `drain()` 收敛，睡眠会让测试时快时慢还偶发红。
2. 断言看**库里的行**（真行为），不看队列内部计数（实现细节）。
"""

import pytest
from sqlalchemy import func, select

from app.models import Message
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many
from app.write_queue import WriteQueue


async def count_messages(factory, conversation_id: int) -> int:
    async with factory() as session:
        return await session.scalar(
            select(func.count())
            .select_from(Message)
            .where(Message.conversation_id == conversation_id)
        )


async def make_conversation(factory) -> int:
    async with factory() as session:
        return await create_conversation(session, user_id="u-queue-test")


@pytest.mark.asyncio
async def test_enqueue_persists_rows(sqlite_session_factory):
    cid = await make_conversation(sqlite_session_factory)

    q = WriteQueue(sqlite_session_factory, maxsize=10)
    q.start()
    q.enqueue([MessageRow(cid, "assistant", "你好", None, None)])
    await q.drain()

    assert await count_messages(sqlite_session_factory, cid) == 1


@pytest.mark.asyncio
async def test_worker_survives_repository_error(monkeypatch, sqlite_session_factory):
    """单批失败不能弄死 worker，后续批次照常落库。

    这不是理论风险：真库抖一下、约束冲突一次，worker 若就此退出，
    这一整轮之后的写入全部无声消失，而调用方早已返回 200。
    """
    cid = await make_conversation(sqlite_session_factory)

    calls = {"n": 0}

    async def flaky(session, rows):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("模拟落库失败")
        await append_many(session, rows)

    # 打的是 write_queue 模块里的名字，仓储本身不动
    monkeypatch.setattr("app.write_queue.append_many", flaky)

    q = WriteQueue(sqlite_session_factory, maxsize=10)
    q.start()
    q.enqueue([MessageRow(cid, "user", "第一批", None, None)])
    q.enqueue([MessageRow(cid, "user", "第二批", None, None)])
    await q.drain()

    assert calls["n"] == 2, "第二批应该真的又走了一次落库"
    assert await count_messages(sqlite_session_factory, cid) == 1, "只有第二批该进库"
    # 落库失败同样是"丢数据"，必须记进健康指标——只记队列满的话，
    # 库一直挂着的进程会对外显示 dropped=0。
    assert q.dropped == 1


@pytest.mark.asyncio
async def test_enqueue_drops_when_full_and_keeps_running(sqlite_session_factory):
    """队列满就丢弃并记账，不抛——调用方在 finally 里，抛了没人接。"""
    cid = await make_conversation(sqlite_session_factory)

    q = WriteQueue(sqlite_session_factory, maxsize=1)
    # 先不 start()：没有 worker 消费，第一条就把它占满了
    q.enqueue([MessageRow(cid, "user", "第一条", None, None)])
    q.enqueue([MessageRow(cid, "user", "第二条", None, None)])  # 丢 1 条
    q.enqueue(
        [
            MessageRow(cid, "user", "第三条", None, None),
            MessageRow(cid, "user", "第四条", None, None),
        ]
    )  # 丢 2 条

    # 期望 3 而不是 2：钉住「记的是消息条数」。按批次记会得到 2——
    # 每批都只有 1 条的话两种语义算出来一样，那就不叫钉住了。
    assert q.dropped == 3

    # 丢过之后队列还得能用：起 worker，先前留下的那条照常落库
    q.start()
    await q.drain()
    assert await count_messages(sqlite_session_factory, cid) == 1


@pytest.mark.asyncio
async def test_drain_flushes_pending_before_returning(sqlite_session_factory):
    """drain 返回时，之前投进去的必须全在库里。"""
    cid = await make_conversation(sqlite_session_factory)

    # maxsize 必须大于「同步投递的批次总数」：worker 只在 await 点推进，
    # 下面这段循环期间它一次都跑不了，队列满了就会按设计丢弃（见上一条测试）。
    # 生产给的是 1000，离这种规模的突发很远。
    q = WriteQueue(sqlite_session_factory, maxsize=100)
    q.start()
    for i in range(20):
        q.enqueue([MessageRow(cid, "user", f"第{i}条", None, None)])
    await q.drain()

    assert await count_messages(sqlite_session_factory, cid) == 20


@pytest.mark.asyncio
async def test_wait_writes_returns_after_prior_rows_persisted(
    sqlite_session_factory,
):
    """屏障返回时，之前入队的行必须已在库里（ch07 每轮读历史前用）。"""
    cid = await make_conversation(sqlite_session_factory)
    q = WriteQueue(sqlite_session_factory, maxsize=10)
    q.start()
    q.enqueue([MessageRow(cid, "assistant", "前一条", None, None)])

    assert await q.wait_writes(timeout=1) is True
    assert await count_messages(sqlite_session_factory, cid) == 1

    await q.drain()


@pytest.mark.asyncio
async def test_wait_writes_times_out_when_queue_not_consumed(
    sqlite_session_factory,
):
    """没有 worker 消费时必须超时返回 False，不能挂死请求。"""
    q = WriteQueue(sqlite_session_factory, maxsize=1)

    assert await q.wait_writes(timeout=0.01) is False


@pytest.mark.asyncio
async def test_wait_writes_returns_false_when_queue_full(sqlite_session_factory):
    """队列满时投不进屏障，返回 False；调用方只 warning 继续。"""
    cid = await make_conversation(sqlite_session_factory)
    q = WriteQueue(sqlite_session_factory, maxsize=1)
    q.enqueue([MessageRow(cid, "user", "占满", None, None)])

    assert await q.wait_writes(timeout=0.01) is False


@pytest.mark.asyncio
async def test_barrier_does_not_block_drain(sqlite_session_factory):
    """屏障只是队列里的一件特殊包裹，不能拦住关停时的 drain。"""
    cid = await make_conversation(sqlite_session_factory)
    q = WriteQueue(sqlite_session_factory, maxsize=10)
    q.start()
    q.enqueue([MessageRow(cid, "user", "一条", None, None)])
    assert await q.wait_writes(timeout=1) is True

    await q.drain()

    assert await count_messages(sqlite_session_factory, cid) == 1
