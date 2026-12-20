"""ch10 人工抽审与错例复核：确定性抽样、Markdown 渲染、纠偏校验合并。"""

import random
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from app.topics.taxonomy import LABELS, render_taxonomy, validate_labels


def _is_multi(record: dict[str, Any]) -> bool:
    return len(record.get("labels") or []) >= 2


def _is_boundary(record: dict[str, Any]) -> bool:
    return str(record.get("bucket", "")).startswith("boundary:")


def _is_real(record: dict[str, Any]) -> bool:
    return record.get("origin") == "real"


def select_spotcheck(
    records: Sequence[dict[str, Any]], *, n: int = 40, seed: int = 42
) -> list[dict[str, Any]]:
    """确定性分层抽 n 条（排除验收种子）：17 类全覆 + 多标签≥10 + 真实≥4 + 边界≥8。"""
    candidates = [
        dict(record)
        for record in records
        if record.get("origin") != "acceptance"
    ]
    if not candidates or n <= 0:
        return []
    rng = random.Random(seed)
    order = list(range(len(candidates)))
    rng.shuffle(order)
    selected: list[int] = []
    selected_set: set[int] = set()

    def _add(index: int) -> bool:
        if index in selected_set or len(selected) >= n:
            return False
        selected_set.add(index)
        selected.append(index)
        return True

    for label in LABELS:
        if len(selected) >= n:
            break
        for index in order:
            if index in selected_set:
                continue
            if label in (candidates[index].get("labels") or []):
                _add(index)
                break

    def _ensure(predicate, target: int) -> None:
        current = sum(1 for index in selected if predicate(candidates[index]))
        for index in order:
            if current >= target or len(selected) >= n:
                break
            if index in selected_set:
                continue
            if predicate(candidates[index]) and _add(index):
                current += 1

    _ensure(_is_multi, 10)
    real_total = sum(1 for record in candidates if _is_real(record))
    _ensure(_is_real, min(4, real_total))
    _ensure(_is_boundary, 8)

    for index in order:
        if len(selected) >= n:
            break
        _add(index)

    return [candidates[index] for index in sorted(selected)]


def _md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_spotcheck_md(sampled: Sequence[dict[str, Any]]) -> str:
    lines = [
        "# ch10 标注抽审表",
        "",
        f"共抽样 {len(sampled)} 条。没写的 id 视为确认原预标。",
        "要纠偏请修改 `data/topic/spotcheck_corrections.json`，格式：",
        '`{"<id>": ["标签1", "标签2"]}`（标签必须是 17 类中文原名之一，其他只单独出现）。',
        "",
        "| id | 来源 | 问题 | LLM 预标 |",
        "|---|---|---|---|",
    ]
    for record in sampled:
        prelabels = record.get("prelabels") or record.get("labels") or []
        lines.append(
            "| {id} | {origin} | {text} | {labels} |".format(
                id=_md_escape(record.get("id", "")),
                origin=_md_escape(record.get("origin", "")),
                text=_md_escape(record.get("text", "")),
                labels=_md_escape("、".join(prelabels)),
            )
        )
    lines.extend(
        [
            "",
            "## 17 类边界说明",
            "",
            render_taxonomy(),
            "",
            "应用纠偏：`uv run python -m scripts.apply_topic_review`",
        ]
    )
    return "\n".join(lines) + "\n"


def apply_spotcheck_corrections(
    records: Sequence[dict[str, Any]],
    corrections: dict[str, list[str]],
    sampled_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """校验并合并抽审纠偏；幂等（未纠偏或纠回预标则 corrected=False）。"""
    if not isinstance(corrections, dict):
        raise ValueError("spotcheck_corrections.json 必须是 JSON 对象")
    sampled = {str(item_id) for item_id in sampled_ids}
    known_ids = {str(record["id"]) for record in records}
    missing = sampled - known_ids
    if missing:
        raise ValueError(f"抽审样本 id 不存在于 labeled.jsonl：{sorted(missing)}")
    unknown = set(corrections) - sampled
    if unknown:
        raise ValueError(f"纠偏 id 不在抽审样本中：{sorted(unknown)}")
    normalized: dict[str, list[str]] = {}
    for item_id, labels in corrections.items():
        if not isinstance(labels, (list, tuple)) or isinstance(labels, (str, bytes)):
            raise ValueError(f"{item_id} 的纠偏标签必须是列表")
        try:
            normalized[str(item_id)] = validate_labels(labels)
        except ValueError as exc:
            raise ValueError(f"{item_id} 纠偏标签非法：{exc}") from exc

    updated: list[dict[str, Any]] = []
    corrected_ids: list[str] = []
    for record in records:
        rec_id = str(record["id"])
        if rec_id not in sampled:
            updated.append(dict(record))
            continue
        prelabels = validate_labels(
            record.get("prelabels") or record.get("labels") or []
        )
        target = list(normalized.get(rec_id, prelabels))
        out = dict(record)
        out["prelabels"] = prelabels
        out["labels"] = target
        is_corrected = target != prelabels
        out["corrected"] = is_corrected
        if is_corrected:
            corrected_ids.append(rec_id)
        updated.append(out)

    sampled_count = len(sampled)
    corrected_count = len(corrected_ids)
    report = {
        "sampled": sampled_count,
        "corrected": corrected_count,
        "agreement_rate": round(
            (sampled_count - corrected_count) / sampled_count, 4
        )
        if sampled_count
        else 0.0,
        "corrections": normalized,
        "corrected_ids": corrected_ids,
        "applied_at": datetime.now(timezone.utc).isoformat(),
    }
    return updated, report


def apply_error_review_corrections(
    corrections: dict[str, dict[str, Any]],
    error_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """校验并汇总错例人工复核（model_wrong / label_wrong）。"""
    if not isinstance(corrections, dict):
        raise ValueError("error_review_corrections.json 必须是 JSON 对象")
    row_ids = {str(row["id"]) for row in error_rows}
    unknown = set(corrections) - row_ids
    if unknown:
        raise ValueError(f"复核 id 不在错例清单中：{sorted(unknown)}")
    items: list[dict[str, Any]] = []
    counts = {"model_wrong": 0, "label_wrong": 0}
    for item_id, entry in corrections.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{item_id} 的复核项必须是对象")
        verdict = entry.get("verdict")
        if verdict not in counts:
            raise ValueError(f"{item_id} 的 verdict 非法：{verdict!r}")
        corrected_labels = None
        if verdict == "label_wrong":
            if "corrected_labels" not in entry:
                raise ValueError(f"{item_id} 判 label_wrong 必须带 corrected_labels")
            try:
                corrected_labels = validate_labels(
                    entry.get("corrected_labels") or []
                )
            except ValueError as exc:
                raise ValueError(
                    f"{item_id} 的 corrected_labels 非法：{exc}"
                ) from exc
        elif entry.get("corrected_labels") is not None:
            try:
                corrected_labels = validate_labels(entry["corrected_labels"])
            except ValueError as exc:
                raise ValueError(
                    f"{item_id} 的 corrected_labels 非法：{exc}"
                ) from exc
        counts[verdict] += 1
        items.append(
            {
                "id": str(item_id),
                "verdict": verdict,
                "corrected_labels": corrected_labels,
            }
        )
    return {
        "total_errors": len(error_rows),
        "reviewed": len(items),
        "model_wrong": counts["model_wrong"],
        "label_wrong": counts["label_wrong"],
        "items": items,
    }


def render_error_review_section(report: dict[str, Any] | None) -> str:
    if report is None:
        return "待人工复核（见 data/topic/eval/error_review.md）"
    lines = [
        f"复核 {report.get('reviewed', 0)}/{report.get('total_errors', 0)} 条："
        f"模型错 model_wrong {report.get('model_wrong', 0)} 条，"
        f"标注错 label_wrong {report.get('label_wrong', 0)} 条。"
    ]
    for item in report.get("items", []):
        if item.get("verdict") == "label_wrong":
            lines.append(
                f"- {item['id']}：label_wrong，修正标签 {item.get('corrected_labels')}"
            )
        else:
            lines.append(f"- {item['id']}：model_wrong")
    return "\n".join(lines)
