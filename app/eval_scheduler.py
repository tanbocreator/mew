"""ch09 自动化评估定时器：启动后先睡一个间隔，之后每间隔跑一轮（triggered_by=定时）。

默认延迟导入 `eval.run_eval_pipeline.run_round`，避免 app 模块顶层依赖 eval。
单轮异常只 log warning 不退出；`start()` 幂等，`stop()` 取消并等待 task。
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)


def _default_run_round() -> Callable[[str], Awaitable[Any]]:
    async def runner(triggered_by: str) -> Any:
        # 延迟到真正跑一轮时再 import：eval/ 不可用时不拖垮整服务启动。
        from eval.run_eval_pipeline import run_round

        return await run_round(triggered_by)

    return runner


class EvalScheduler:
    def __init__(
        self,
        *,
        interval_hours: float,
        run_round_fn: Callable[[str], Awaitable[Any]] | None = None,
        interval_seconds: float | None = None,
    ) -> None:
        self._interval_seconds = (
            float(interval_seconds)
            if interval_seconds is not None
            else float(interval_hours) * 3600.0
        )
        self._run_round = run_round_fn or _default_run_round()
        self._task: asyncio.Task | None = None
        self._stopped = False

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stopped = False
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while not self._stopped:
            await asyncio.sleep(self._interval_seconds)
            if self._stopped:
                break
            try:
                await self._run_round("定时")
            except Exception as exc:  # noqa: BLE001 - 单轮失败等下一轮
                logger.warning("定时评估失败（等下一轮）：%s", exc)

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
            logger.warning("评估定时器停止异常：%s", exc)
