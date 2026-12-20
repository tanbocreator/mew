"""ch10 背景旁路 TopicWorker：每 poll 秒看未归类数，攒够一批才调推理服务。

与 `app.flywheel.FlywheelWorker` 同款结构：先睡再查、单轮异常只 warning
不退出、`stop()` 幂等。主链路（/api/chat、Agent、工具）不调用本模块。
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from app.repositories.topic_classifications import count_unclassified
from app.topics.batch import classify_pending

logger = logging.getLogger(__name__)


class TopicWorker:
    def __init__(
        self,
        session_factory,
        client_factory: Callable[[], Any],
        *,
        poll_interval: float = 30.0,
        batch_min_size: int = 10,
        batch_size: int = 64,
    ) -> None:
        self._session_factory = session_factory
        self._client_factory = client_factory
        self._poll_interval = poll_interval
        self._batch_min_size = batch_min_size
        self._batch_size = batch_size
        self._task: asyncio.Task | None = None
        self._stopped = False

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stopped = False
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while not self._stopped:
            await asyncio.sleep(self._poll_interval)
            if self._stopped:
                break
            try:
                async with self._session_factory() as session:
                    pending = await count_unclassified(session)
                if pending < self._batch_min_size:
                    continue
                client = self._client_factory()
                await classify_pending(
                    self._session_factory, client, limit=self._batch_size
                )
            except Exception as exc:  # noqa: BLE001 - 单轮异常不让 worker 退出
                logger.warning("主题分类 worker 轮询异常：%s", exc)

    async def stop(self) -> None:
        self._stopped = True
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("主题分类 worker 停止异常：%s", exc)
