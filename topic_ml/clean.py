"""ch10 清洗：归一化去重键、优先级去重、规则清洗 + LLM 错别字修补（失败回退）。"""

import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from app.topics.text_clean import clean_rules

_ORIGIN_PRIORITY = {"real": 0, "acceptance": 1, "synthetic": 2}
_MAX_TEXT_CHARS = 512


def normalize_key(text: str) -> str:
    """去空白/标点并转小写，用于精确去重。"""
    return re.sub(r"[\W_]+", "", text).lower()


def dedupe_records(
    records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按 real > acceptance > synthetic 保留同归一化键首条；kept 保持输入顺序。"""
    indexed = list(enumerate(records))
    indexed.sort(
        key=lambda pair: (
            _ORIGIN_PRIORITY.get(pair[1].get("origin", ""), 99),
            pair[0],
        )
    )
    kept_indices: set[int] = set()
    seen_keys: set[str] = set()
    dropped: list[dict[str, Any]] = []
    for index, record in indexed:
        key = normalize_key(
            str(record.get("text") or record.get("raw_text") or "")
        )
        if key in seen_keys:
            dropped.append(record)
        else:
            seen_keys.add(key)
            kept_indices.add(index)
    kept = [record for index, record in enumerate(records) if index in kept_indices]
    return kept, dropped


async def clean_records(
    records: Sequence[dict[str, Any]],
    cleaner: Callable[[list[tuple[str, str]]], Awaitable[dict[str, str]]],
    *,
    batch_size: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """规则清洗打底 + 批量 LLM 纠错；LLM 缺失/空/超长/异常逐条回退规则文本。"""
    summary = {
        "total_input": len(records),
        "llm_changed": 0,
        "fallback": 0,
        "dropped_empty": 0,
    }
    prepared: list[tuple[int, dict[str, Any], str]] = []
    for index, record in enumerate(records):
        rule_text = clean_rules(str(record.get("raw_text", "")))
        if not rule_text.strip():
            summary["dropped_empty"] += 1
            continue
        prepared.append((index, record, rule_text))

    outputs: dict[int, dict[str, Any]] = {}
    for start in range(0, len(prepared), batch_size):
        batch = prepared[start : start + batch_size]
        items = [
            (str(record.get("id", "")), rule_text)
            for _, record, rule_text in batch
        ]
        llm_map: dict[str, str] | None
        try:
            raw_map = await cleaner(items)
            if not isinstance(raw_map, dict):
                raise TypeError("cleaner 返回值不是 dict")
            llm_map = raw_map
        except Exception:  # noqa: BLE001 - 整批失败按规则文本回退
            llm_map = None

        for index, record, rule_text in batch:
            final_text = rule_text
            if llm_map is None:
                summary["fallback"] += 1
            else:
                item_id = str(record.get("id", ""))
                candidate = llm_map.get(item_id)
                candidate_text = candidate.strip() if isinstance(candidate, str) else ""
                if candidate_text and len(candidate_text) <= _MAX_TEXT_CHARS:
                    final_text = candidate_text
                else:
                    summary["fallback"] += 1
                    final_text = rule_text
            if not final_text.strip():
                summary["dropped_empty"] += 1
                continue
            if final_text != rule_text:
                summary["llm_changed"] += 1
            out = dict(record)
            out["raw_text"] = str(record.get("raw_text", ""))
            out["text"] = final_text
            outputs[index] = out

    ordered = [outputs[index] for index in sorted(outputs)]
    return ordered, summary
