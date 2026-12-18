"""ch09 数据飞轮流水线：轮询未归并的低置信度原话 → 标准化 → 查重 → 入 review_queue。

单条处理流程：
1. 用 LLM 把口语原话标准化成 FAQ 式问题 + 示例答案（`GapNormalization`）；
2. 取 `review_queue` 待审候选，让模型判断是否同一个意思（`GapDedupe`）；
3. 命中且 id 合法 → `merge_and_link`（出现次数 +1 并回写落点）；
   未命中/非法 id → `create_and_link` 新建缺口并回写落点。

失败（超时/异常/空输出）不写 `matched_review_id`，批量处理层用内存冷却退避重试；
`process_pending_once` 一次只取一批，成功条数作为返回值。
"""

import asyncio
import logging
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import select

from app.config import settings
from app.models import LowConfidenceQuestion
from app.prompts.flywheel import (
    DEDUPE_SYSTEM_PROMPT,
    NORMALIZE_SYSTEM_PROMPT,
    GapDedupe,
    GapNormalization,
    render_dedupe_input,
    render_normalize_input,
)
from app.repositories.review_queue import (
    create_and_link,
    list_queue,
    merge_and_link,
)

logger = logging.getLogger(__name__)

# 冷却退避：第 n 次失败等 min(10 * 2^(n-1), 300) 秒。
COOLDOWN_BASE_SECONDS = 10.0
COOLDOWN_MAX_SECONDS = 300.0


async def normalize_question(
    row: Any, model: Any, *, timeout: float
) -> GapNormalization:
    """标准化一条原话；空问题/空答案视为失败（抛 ValueError）。"""
    structured = model.with_structured_output(
        GapNormalization, method="function_calling"
    )
    result = await asyncio.wait_for(
        structured.ainvoke(
            [
                SystemMessage(content=NORMALIZE_SYSTEM_PROMPT),
                HumanMessage(content=render_normalize_input(row)),
            ]
        ),
        timeout=timeout,
    )
    question = (getattr(result, "normalized_question", "") or "").strip()
    answer = (getattr(result, "suggested_answer", "") or "").strip()
    if not question or not answer:
        raise ValueError("标准化输出为空")
    if len(question) > 512:
        logger.warning("标准化问题超过 512 字，已截断")
        question = question[:512].rstrip()
    return GapNormalization(normalized_question=question, suggested_answer=answer)


async def find_duplicate(
    normalized_question: str,
    candidates: list[tuple[int, str]],
    model: Any,
    *,
    timeout: float,
) -> int | None:
    """返回命中的待审缺口 id；无候选/不重复/非法 id 一律返回 None。"""
    if not candidates:
        return None
    structured = model.with_structured_output(
        GapDedupe, method="function_calling"
    )
    result = await asyncio.wait_for(
        structured.ainvoke(
            [
                SystemMessage(content=DEDUPE_SYSTEM_PROMPT),
                HumanMessage(
                    content=render_dedupe_input(
                        normalized_question, candidates
                    )
                ),
            ]
        ),
        timeout=timeout,
    )
    if not getattr(result, "is_duplicate", False):
        return None
    matched_id = getattr(result, "matched_id", None)
    valid_ids = {gap_id for gap_id, _ in candidates}
    if matched_id in valid_ids:
        return matched_id
    logger.warning(
        "查重返回不存在的 matched_id=%r，按新问题处理", matched_id
    )
    return None


async def process_row(
    row_id: int,
    *,
    session_factory,
    model_factory: Callable[[], Any],
    timeout: float = settings.flywheel_llm_timeout_seconds,
) -> bool:
    """处理一条未归并原话；成功返回 True，行不存在/已归并返回 False。"""
    async with session_factory() as session:
        row = await session.get(LowConfidenceQuestion, row_id)
        if row is None or row.matched_review_id is not None:
            return False
        snapshot = SimpleNamespace(
            raw_question=row.raw_question,
            source=row.source,
            reason=row.reason,
            retrieved_chunks=row.retrieved_chunks,
        )

    model = model_factory()
    normalization = await normalize_question(
        snapshot, model, timeout=timeout
    )

    async with session_factory() as session:
        pending = await list_queue(
            session,
            status="待审",
            limit=settings.flywheel_dedupe_candidate_limit,
        )
        candidates = [(gap.id, gap.normalized_question) for gap in pending]

    duplicate_id = await find_duplicate(
        normalization.normalized_question,
        candidates,
        model,
        timeout=timeout,
    )

    async with session_factory() as session:
        merged = False
        if duplicate_id is not None:
            merged = await merge_and_link(
                session,
                gap_id=duplicate_id,
                low_confidence_id=row_id,
            )
        if not merged:
            await create_and_link(
                session,
                normalized_question=normalization.normalized_question,
                ai_suggested_answer=normalization.suggested_answer,
                low_confidence_id=row_id,
            )
    return True


async def process_pending_once(
    *,
    session_factory,
    model_factory: Callable[[], Any],
    batch_size: int = 5,
    timeout: float = 15.0,
    cooldowns: dict[int, tuple[int, float]] | None = None,
    now: Callable[[], float] = time.monotonic,
) -> int:
    """扫一轮未归并行并处理至多 batch_size 条；返回成功处理条数。"""
    if cooldowns is None:
        cooldowns = {}
    current = now()

    selected_ids: list[int] = []
    last_id = 0
    page_size = max(100, batch_size * 3)
    while len(selected_ids) < batch_size:
        async with session_factory() as session:
            page = list(
                await session.scalars(
                    select(LowConfidenceQuestion.id)
                    .where(LowConfidenceQuestion.matched_review_id.is_(None))
                    .where(LowConfidenceQuestion.id > last_id)
                    .order_by(LowConfidenceQuestion.id)
                    .limit(page_size)
                )
            )
        if not page:
            break
        for row_id in page:
            last_id = row_id
            entry = cooldowns.get(row_id)
            if entry is not None and entry[1] > current:
                continue
            selected_ids.append(row_id)
            if len(selected_ids) >= batch_size:
                break

    processed = 0
    for row_id in selected_ids:
        try:
            ok = await process_row(
                row_id,
                session_factory=session_factory,
                model_factory=model_factory,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001 - 单条失败不拖垮整批
            attempts = cooldowns.get(row_id, (0, 0.0))[0] + 1
            delay = min(
                COOLDOWN_BASE_SECONDS * (2 ** (attempts - 1)),
                COOLDOWN_MAX_SECONDS,
            )
            cooldowns[row_id] = (attempts, now() + delay)
            logger.warning(
                "飞轮处理失败 low_confidence_id=%s attempts=%s：%s",
                row_id,
                attempts,
                exc,
            )
            continue
        if ok:
            cooldowns.pop(row_id, None)
            processed += 1
        else:
            cooldowns.pop(row_id, None)
    return processed


class FlywheelWorker:
    """lifespan 持有的后台轮询任务：定时扫未归并原话并处理一批。

    每次循环先睡 `poll_interval` 再跑一轮（启动瞬间不打上游）；单轮异常
    只 log warning 不退出；`stop()` 取消并等待 task，幂等。
    """

    def __init__(
        self,
        session_factory,
        model_factory: Callable[[], Any],
        *,
        poll_interval: float = 3.0,
        batch_size: int = 5,
        timeout: float = 15.0,
    ) -> None:
        self._session_factory = session_factory
        self._model_factory = model_factory
        self._poll_interval = poll_interval
        self._batch_size = batch_size
        self._timeout = timeout
        self._cooldowns: dict[int, tuple[int, float]] = {}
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
                await process_pending_once(
                    session_factory=self._session_factory,
                    model_factory=self._model_factory,
                    batch_size=self._batch_size,
                    timeout=self._timeout,
                    cooldowns=self._cooldowns,
                )
            except Exception as exc:  # noqa: BLE001 - 单轮异常不让 worker 退出
                logger.warning("飞轮 worker 轮询异常：%s", exc)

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
            logger.warning("飞轮 worker 停止异常：%s", exc)
