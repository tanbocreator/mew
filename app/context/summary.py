"""后台摘要任务管理器（ch07 spec §8.1/§8.4）。

`trigger` 只建 asyncio task 就返回，当前轮继续走图；摘要完成最早被下一轮
看到。任务成功时在一个事务里插分段、追投影、推锚点；失败/超时/取消都不
写库、不挪锚点，下一轮还会再触发。

同一会话只允许一个在飞任务（`_inflight`），重复触发记 `summary skip`。
关停时 `drain()` 等任务到总超时再取消，不让摘要写到一个已 dispose 的库上。
"""

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.prompts.summary import SUMMARY_SYSTEM_PROMPT, render_summary_transcript
from app.repositories.summaries import append_and_advance

logger = logging.getLogger("app.context.summary")


class SummaryTaskManager:
    """进程内摘要调度器；不引 worker/队列，任务只写摘要。"""

    def __init__(
        self,
        session_factory,
        model_factory: Callable[[], BaseChatModel],
        *,
        timeout: float,
        max_output_tokens: int,
        max_chars: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session_factory = session_factory
        self._model_factory = model_factory
        self._timeout = timeout
        self._max_output_tokens = max_output_tokens
        self._max_chars = max_chars
        self._clock = clock
        self._tasks: set[asyncio.Task[Any]] = set()
        self._inflight: set[int] = set()

    def trigger(
        self,
        *,
        conversation_id: int,
        messages: Sequence[BaseMessage],
        from_msg_id: int,
        upto_msg_id: int,
        layer2_tokens: int = 0,
        layer2_budget: int = 0,
    ) -> bool:
        """起一个摘要任务；在飞/空输入/空边界返回 False。"""
        if conversation_id in self._inflight:
            logger.info(
                "summary skip conversation=%s reason=inflight", conversation_id
            )
            return False

        transcript = render_summary_transcript(messages)
        if not transcript.strip() or from_msg_id is None or upto_msg_id is None:
            logger.info(
                "summary skip conversation=%s reason=empty", conversation_id
            )
            return False

        logger.info(
            "summary trigger conversation=%s 层2 约 %d token > 预算 %d",
            conversation_id,
            layer2_tokens,
            layer2_budget,
        )
        self._inflight.add(conversation_id)
        try:
            task = asyncio.create_task(
                self._run(
                    conversation_id=conversation_id,
                    transcript=transcript,
                    from_msg_id=from_msg_id,
                    upto_msg_id=upto_msg_id,
                )
            )
        except RuntimeError as exc:  # 没有运行中的事件循环
            self._inflight.discard(conversation_id)
            logger.warning(
                "summary fail conversation=%s elapsed_ms=0 error=%s",
                conversation_id,
                exc,
            )
            return False

        self._tasks.add(task)
        task.add_done_callback(
            lambda finished: self._finish(conversation_id, finished)
        )
        return True

    async def _run(
        self,
        *,
        conversation_id: int,
        transcript: str,
        from_msg_id: int,
        upto_msg_id: int,
    ) -> None:
        started = self._clock()
        logger.info(
            "summary start conversation=%s from=%s upto=%s messages=%d",
            conversation_id,
            from_msg_id,
            upto_msg_id,
            transcript.count("用户："),
        )
        try:
            model = self._model_factory()
            binder = getattr(model, "bind", None)
            bound = (
                binder(max_tokens=self._max_output_tokens)
                if binder is not None
                else model
            )
            result = await asyncio.wait_for(
                bound.ainvoke(
                    [
                        SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
                        HumanMessage(content=transcript),
                    ]
                ),
                timeout=self._timeout,
            )
            text = (getattr(result, "text", "") or "").strip()
            if not text:
                raise ValueError("摘要为空")
            if len(text) > self._max_chars:
                text = text[: max(0, self._max_chars - 1)] + "…"

            async with self._session_factory() as session:
                seq = await append_and_advance(
                    session,
                    conversation_id=conversation_id,
                    content=text,
                    from_msg_id=from_msg_id,
                    upto_msg_id=upto_msg_id,
                )
            logger.info(
                "summary done conversation=%s 第%d段 chars=%d elapsed_ms=%d",
                conversation_id,
                seq,
                len(text),
                int((self._clock() - started) * 1000),
            )
        except asyncio.CancelledError:
            logger.warning(
                "summary fail conversation=%s elapsed_ms=%d error=cancelled",
                conversation_id,
                int((self._clock() - started) * 1000),
            )
            raise
        except Exception as exc:  # noqa: BLE001 - 摘要失败不能打挂聊天
            logger.warning(
                "summary fail conversation=%s elapsed_ms=%d error=%s",
                conversation_id,
                int((self._clock() - started) * 1000),
                exc,
            )

    def _finish(self, conversation_id: int, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        self._inflight.discard(conversation_id)

    async def drain(self) -> None:
        """等所有在飞任务到总超时；等不完取消并留痕。"""
        tasks = list(self._tasks)
        if not tasks:
            return
        _, pending = await asyncio.wait(tasks, timeout=self._timeout)
        if not pending:
            return
        logger.warning("summary drain 超时，取消 %d 个任务", len(pending))
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
