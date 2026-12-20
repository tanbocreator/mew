"""ch10 LLM 预标：批量并发、整批/单条重试、非法标签拒绝、失败条落 errors。"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from app.topics.taxonomy import validate_labels

LabelFn = Callable[[list[tuple[str, str]]], Awaitable[dict[str, list[str]]]]


async def _try_label(
    label_fn: LabelFn, items: list[tuple[str, str]]
) -> dict[str, list[str]]:
    result = await label_fn(items)
    if not isinstance(result, dict):
        raise ValueError("label_fn 返回值不是 dict")
    validated: dict[str, list[str]] = {}
    for item_id, _ in items:
        if item_id not in result:
            raise ValueError(f"预标结果缺少 id：{item_id}")
        labels = result[item_id]
        if not isinstance(labels, (list, tuple)) or isinstance(labels, (str, bytes)):
            raise ValueError(f"id={item_id} 的 labels 不是列表")
        validated[item_id] = validate_labels(labels)
    return validated


async def _label_batch(
    records: Sequence[dict[str, Any]], label_fn: LabelFn
) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    items = [(str(rec["id"]), str(rec.get("text", ""))) for rec in records]
    # 整批初次 + 整批重试一次
    for _ in range(2):
        try:
            return await _try_label(label_fn, items), []
        except Exception:  # noqa: BLE001 - 失败后拆单条重试
            continue
    validated: dict[str, list[str]] = {}
    errors: list[dict[str, Any]] = []
    for item in items:
        try:
            validated.update(await _try_label(label_fn, [item]))
        except Exception as exc:  # noqa: BLE001 - 单条失败不拖垮整批
            errors.append({"id": item[0], "error": str(exc)})
    return validated, errors


async def prelabel_records(
    records: Sequence[dict[str, Any]],
    label_fn: LabelFn,
    *,
    batch_size: int = 15,
    concurrency: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """给清洗后的记录预标；成功记录含 prelabels/labels/corrected=False。"""
    if not records:
        return [], []
    batches = [
        list(records[index : index + batch_size])
        for index in range(0, len(records), batch_size)
    ]
    semaphore = asyncio.Semaphore(concurrency)

    async def _guarded(batch):
        async with semaphore:
            return await _label_batch(batch, label_fn)

    results = await asyncio.gather(*[_guarded(batch) for batch in batches])
    label_map: dict[str, list[str]] = {}
    errors: list[dict[str, Any]] = []
    for validated, batch_errors in results:
        label_map.update(validated)
        errors.extend(batch_errors)

    labeled: list[dict[str, Any]] = []
    for record in records:
        labels = label_map.get(str(record["id"]))
        if labels is None:
            continue
        out = dict(record)
        out["prelabels"] = list(labels)
        out["labels"] = list(labels)
        out["corrected"] = False
        labeled.append(out)
    return labeled, errors
