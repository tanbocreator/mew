"""收尾写入的队列与后台 worker（spec §4.5）。

存在的理由只有一条：ch01 定死了「SSE 生成器的 `finally` 里任何 `await`
都会被立刻再次取消」——客户端一断连，那里连写完一行日志都做不到。而
ch02 要求对话落库，于是**响应开始之后**产生的写入不能再 `await`，只能
投进队列交给别的任务去做。所以 `enqueue` 是同步、非阻塞的：那是它的
存在理由，不是风格选择。

满了为什么是「丢并记账」而不是「阻塞等」：调用点在 `finally` 里，它
没有第二个选择余地，阻塞等于把断连的用户连着他的连接一起卡在这里。
丢掉的条数记在 `dropped` 上——静默丢数据比丢掉更难查。
"""

import asyncio
import logging
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.messages import MessageRow, append_many

logger = logging.getLogger(__name__)


class _Stop:
    """队列哨兵：一个只用来表示「收工」的标记类型。

    队列里流的东西永远是非空 list（`enqueue` 会 `list()` 并早退空序列），
    所以拿 `None` 或空列表当哨兵今天也不会撞车——用独立类型换的不是安全，
    是**读取点那行判断的自解释性**：`isinstance(batch, _Stop)` 一眼就是
    「该收工了」，而 `batch is None` 会逼读者回来看协议里 `None` 算什么。
    """


_STOP = _Stop()


class _Barrier:
    """队列里的「等一等」包裹（ch07）。

    worker 处理到它时只 `event.set()`，不落库。`wait_writes` 把屏障投进
    FIFO 队列，event 被 set 就说明**之前已入队**的写入都处理完了。它保证
    不了还没入队的东西——同一会话并发两轮不在保证范围。
    """

    def __init__(self) -> None:
        self.event = asyncio.Event()


class WriteQueue:
    """把一批批消息从「不能 await 的地方」搬到数据库。

    生命周期：`start()` 一次（app 启动时），`drain()` 一次（**进程关停时**，
    在 lifespan 的关闭分支里）。**请求收尾不要调 `drain()`**——它是终止态，
    调完之后 worker 不再消费，后续每一个请求的 `enqueue` 都会落进一个没有
    消费者的队列，持久化从第一个请求之后全死。请求收尾只调 `enqueue`。
    （要「重启」就是另一个需求了，ch02 用不到，YAGNI。）
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        maxsize: int = 1000,
    ) -> None:
        self._session_factory = session_factory
        self._queue: asyncio.Queue[list[MessageRow] | _Stop | _Barrier] = (
            asyncio.Queue(maxsize=maxsize)
        )
        self._task: asyncio.Task[None] | None = None
        self._dropped = 0

    def start(self) -> None:
        """起后台 worker。

        已在跑就什么都不做：重复起会多出一个消费者，而 `drain()` 的哨兵
        只停得掉一个——另一个会让 `await task` 永远等下去，那是挂死。
        """
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._worker())

    def enqueue(self, rows: Sequence[MessageRow]) -> None:
        """同步、非阻塞地投一批消息；队列满则丢弃并记账。"""
        if not rows:
            return
        batch = list(rows)
        try:
            self._queue.put_nowait(batch)
        except asyncio.QueueFull:
            self._dropped += len(batch)
            logger.warning(
                "写队列已满，丢弃 %d 条消息（累计 %d 条）", len(batch), self._dropped
            )

    async def wait_writes(self, timeout: float) -> bool:
        """等「已入队」的写入落库；超时或队列满返回 False。

        ch07 每轮读 `messages` 前调用：上一轮的最终 assistant 是经队列
        异步落库的，不屏障就可能读到缺一条的历史。调用方拿到 False 只记
        warning 继续——聊天不能被一次落库慢拖死。
        """
        barrier = _Barrier()
        try:
            self._queue.put_nowait(barrier)
        except asyncio.QueueFull:
            logger.warning("写队列已满，屏障无法入队，本轮历史可能缺尾部")
            return False

        try:
            await asyncio.wait_for(barrier.event.wait(), timeout)
        except TimeoutError:
            logger.warning(
                "写队列屏障超时（%.2fs），本轮历史可能缺尾部", timeout
            )
            return False
        return True

    @property
    def dropped(self) -> int:
        """累计被丢弃的消息**条数**（不是批次数）。

        两种丢法都算：队列满（`enqueue`）和落库失败（worker）。只统计前者
        会让"库挂了"看起来像零丢失。

        累计值，`drain()` 不重置——它是对外的健康指标，抹掉等于把
        「刚才丢过数据」这件事藏起来。
        """
        return self._dropped

    async def drain(self) -> None:
        """投哨兵、等 worker 收工；返回时之前投进去的写入全在库里。

        终止性的：之后 worker 不再消费，队列也不会有新消费者。
        """
        task = self._task
        if task is None:
            return
        # 队列满时这里会等 worker 腾出位置——worker 活着就必然等得到
        await self._queue.put(_STOP)
        await task
        self._task = None

    async def _worker(self) -> None:
        """取批次 → 落库，循环到收到哨兵。

        落库失败**只记日志、不退出循环**：worker 一死，这之后的每一次
        写入都无声消失，而调用方早就 200 返回了——这是本模块最不能出
        的事故。`CancelledError` 是 `BaseException`，不在下面捕获的
        范围里，关停时要能正常穿透。
        """
        while True:
            batch = await self._queue.get()
            if isinstance(batch, _Stop):
                return
            if isinstance(batch, _Barrier):
                batch.event.set()
                continue
            try:
                async with self._session_factory() as session:
                    await append_many(session, batch)
            except Exception:
                # 落库失败同样是"丢弃"：`dropped` 是对外的健康指标，
                # 只记队列满的话，库一直挂着的进程会显示 dropped=0。
                self._dropped += len(batch)
                logger.exception("写队列落库失败，丢弃这一批 %d 条", len(batch))
