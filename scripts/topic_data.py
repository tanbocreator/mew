"""ch10 离线数据管道 CLI：collect / generate / clean（label/spotcheck/split/augment 后续任务补）。

全部用 `uv run python -m scripts.topic_data <子命令>` 运行。产物落 `data/topic/`
（data/ 已 gitignore）。
"""

import argparse
import asyncio
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import select

from app.db import async_session_factory, engine
from app.llm import get_chat_model
from app.models import LowConfidenceQuestion
from app.prompts.topic import (
    CLEAN_SYSTEM_PROMPT,
    GENERATE_SYSTEM_PROMPT,
    LABEL_SYSTEM_PROMPT,
    CleanedBatch,
    GeneratedQuestions,
    PrelabelBatch,
    render_clean_input,
    render_generate_input,
    render_label_input,
)
from app.topics.taxonomy import validate_labels
from app.topics.text_clean import clean_rules
from topic_ml.augment import augment_training
from topic_ml.clean import clean_records, dedupe_records, normalize_key
from topic_ml.generate import build_generation_buckets, generate_all
from topic_ml.io import write_json, write_jsonl, read_jsonl
from topic_ml.label import prelabel_records
from topic_ml.paths import (
    AUGMENT_SUMMARY,
    CLEANED,
    CLEAN_SUMMARY,
    LABELED,
    LABEL_ERRORS,
    LABEL_QA,
    RAW_REAL,
    RAW_SYNTHETIC,
    SPOTCHECK_CORRECTIONS,
    SPOTCHECK_MD,
    SPOTCHECK_SAMPLE,
    SPLIT_SUMMARY,
    TEST,
    TRAIN,
    TRAIN_AUGMENTED,
    VAL,
)
from topic_ml.review import render_spotcheck_md, select_spotcheck
from topic_ml.split import (
    ACCEPTANCE_SEEDS,
    SplitError,
    split_summary,
    stratified_split,
    validate_split,
)

LLM_TIMEOUT_SECONDS = 60.0


def _reconfigure_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8")


async def _collect() -> None:
    try:
        async with async_session_factory() as session:
            rows = list(
                await session.scalars(
                    select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id)
                )
            )
        records = [
            {
                "id": f"real-{row.id:04d}",
                "db_id": row.id,
                "source": row.source,
                "raw_text": row.raw_question,
                "created_at": row.created_at.isoformat()
                if row.created_at is not None
                else None,
            }
            for row in rows
        ]
        write_jsonl(RAW_REAL, records)
        print(f"collect: {len(records)} 条真实问题 → {RAW_REAL}")
    finally:
        await engine.dispose()


async def _generate() -> None:
    if not Path(RAW_REAL).exists():
        raise SystemExit("缺少 raw_real.jsonl，请先跑 collect")
    raw_real = read_jsonl(RAW_REAL)
    existing_keys = {
        normalize_key(clean_rules(str(row["raw_text"]))) for row in raw_real
    } | {normalize_key(seed["text"]) for seed in ACCEPTANCE_SEEDS}
    model = get_chat_model()
    structured = model.with_structured_output(
        GeneratedQuestions, method="function_calling"
    )

    async def generate_fn(bucket, count):
        result = await asyncio.wait_for(
            structured.ainvoke(
                [
                    SystemMessage(content=GENERATE_SYSTEM_PROMPT),
                    HumanMessage(
                        content=render_generate_input(
                            bucket["bucket"], bucket["hint_labels"], count
                        )
                    ),
                ]
            ),
            timeout=LLM_TIMEOUT_SECONDS,
        )
        return list(result.questions)

    buckets = build_generation_buckets()
    records = await generate_all(buckets, generate_fn, existing_keys)
    write_jsonl(RAW_SYNTHETIC, records)

    actual_by_bucket: dict[str, int] = {}
    for record in records:
        actual_by_bucket[record["bucket"]] = (
            actual_by_bucket.get(record["bucket"], 0) + 1
        )
    shortfalls = 0
    for bucket in buckets:
        actual = actual_by_bucket.get(bucket["bucket"], 0)
        if actual != bucket["count"]:
            shortfalls += bucket["count"] - actual
            print(
                f"  [缺口] {bucket['bucket']}: 目标 {bucket['count']} 实得 {actual}"
            )
    print(
        f"generate: {len(records)} 条模拟问题（目标 1100，缺口 {shortfalls}）→ {RAW_SYNTHETIC}"
    )


async def _clean() -> None:
    if not Path(RAW_REAL).exists():
        raise SystemExit("缺少 raw_real.jsonl，请先跑 collect")
    records: list[dict] = []
    for row in read_jsonl(RAW_REAL):
        records.append(
            {
                "id": row["id"],
                "origin": "real",
                "source": row.get("source"),
                "raw_text": row["raw_text"],
            }
        )
    if Path(RAW_SYNTHETIC).exists():
        for row in read_jsonl(RAW_SYNTHETIC):
            records.append(
                {
                    "id": row["id"],
                    "origin": "synthetic",
                    "raw_text": row["text"],
                    "bucket": row.get("bucket"),
                    "hint_labels": row.get("hint_labels"),
                }
            )
    model = get_chat_model()
    structured = model.with_structured_output(
        CleanedBatch, method="function_calling"
    )

    async def cleaner(items: list[tuple[str, str]]) -> dict[str, str]:
        result = await asyncio.wait_for(
            structured.ainvoke(
                [
                    SystemMessage(content=CLEAN_SYSTEM_PROMPT),
                    HumanMessage(content=render_clean_input(items)),
                ]
            ),
            timeout=LLM_TIMEOUT_SECONDS,
        )
        return {item.id: item.text for item in result.items}

    cleaned, summary = await clean_records(records, cleaner)
    kept, dropped = dedupe_records(cleaned)
    summary["deduped"] = len(dropped)
    summary["kept"] = len(kept)
    origins: dict[str, int] = {}
    for row in kept:
        origins[row["origin"]] = origins.get(row["origin"], 0) + 1
    summary["origins"] = origins
    write_jsonl(CLEANED, kept)
    write_json(CLEAN_SUMMARY, summary)
    print(f"clean: 输入 {summary['total_input']} → 保留 {len(kept)}，去重 {len(dropped)}，按来源 {origins}")
    print(f"  {summary} → {CLEANED}")


async def _label() -> None:
    if not Path(CLEANED).exists():
        raise SystemExit("缺少 cleaned.jsonl，请先跑 clean")
    cleaned = read_jsonl(CLEANED)
    existing = read_jsonl(LABELED) if Path(LABELED).exists() else []
    existing_by_id = {str(row["id"]): row for row in existing}
    pending = [row for row in cleaned if str(row["id"]) not in existing_by_id]

    model = get_chat_model()
    structured = model.with_structured_output(
        PrelabelBatch, method="function_calling"
    )

    async def label_fn(items: list[tuple[str, str]]) -> dict[str, list[str]]:
        result = await asyncio.wait_for(
            structured.ainvoke(
                [
                    SystemMessage(content=LABEL_SYSTEM_PROMPT),
                    HumanMessage(content=render_label_input(items)),
                ]
            ),
            timeout=LLM_TIMEOUT_SECONDS,
        )
        return {item.id: item.labels for item in result.items}

    new_labeled, errors = await prelabel_records(pending, label_fn)
    new_by_id = {str(row["id"]): row for row in new_labeled}
    cleaned_ids = {str(row["id"]) for row in cleaned}
    merged: list[dict] = []
    for row in cleaned:
        row_id = str(row["id"])
        if row_id in existing_by_id:
            merged.append(existing_by_id[row_id])
        elif row_id in new_by_id:
            merged.append(new_by_id[row_id])
    for row in existing:
        row_id = str(row["id"])
        if row_id not in cleaned_ids:
            merged.append(row)

    present_ids = {str(row["id"]) for row in merged}
    for seed in ACCEPTANCE_SEEDS:
        if seed["id"] in present_ids:
            continue
        canonical = validate_labels(seed["labels"])
        merged.append(
            {
                "id": seed["id"],
                "origin": "acceptance",
                "text": clean_rules(seed["text"]),
                "prelabels": list(canonical),
                "labels": list(canonical),
                "corrected": False,
            }
        )

    mismatches = []
    for row in merged:
        hint = row.get("hint_labels")
        if not hint:
            continue
        prelabels = row.get("prelabels") or row.get("labels") or []
        if set(hint) != set(prelabels):
            mismatches.append(
                {
                    "id": row["id"],
                    "text": row.get("text"),
                    "hint_labels": list(hint),
                    "prelabels": list(prelabels),
                }
            )

    write_jsonl(LABELED, merged)
    write_json(
        LABEL_QA,
        {
            "total": len(merged),
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
        },
    )
    errors_path = Path(LABEL_ERRORS)
    if errors:
        write_jsonl(errors_path, errors)
    else:
        errors_path.unlink(missing_ok=True)
    print(
        f"label: 共 {len(merged)} 条（本次新预标 {len(new_labeled)}，失败 {len(errors)}）"
        f"，配额桶不一致 {len(mismatches)} 条 → {LABELED}"
    )
    if errors:
        print(f"label: {len(errors)} 条预标失败，重跑 label 只补失败条目（详见 {LABEL_ERRORS}）")
        raise SystemExit(1)


def _spotcheck() -> None:
    if not Path(LABELED).exists():
        raise SystemExit("缺少 labeled.jsonl，请先跑 label")
    labeled = read_jsonl(LABELED)
    sampled = select_spotcheck(labeled, n=40, seed=42)
    sampled_ids = [str(row["id"]) for row in sampled]
    write_json(
        SPOTCHECK_SAMPLE,
        {"sampled_ids": sampled_ids, "sampled": sampled},
    )
    md_path = Path(SPOTCHECK_MD)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_spotcheck_md(sampled), encoding="utf-8")
    if not Path(SPOTCHECK_CORRECTIONS).exists():
        write_json(SPOTCHECK_CORRECTIONS, {})
    print(
        f"spotcheck: 抽 {len(sampled)} 条 → {SPOTCHECK_MD}；"
        f"纠偏写到 {SPOTCHECK_CORRECTIONS}（没写的 id 视为确认）"
    )


def _split() -> None:
    if not Path(LABELED).exists():
        raise SystemExit("缺少 labeled.jsonl，请先跑 label")
    labeled = read_jsonl(LABELED)
    try:
        splits = stratified_split(labeled, seed=42)
        validate_split(splits)
    except SplitError as exc:
        print(f"split 校验失败：{exc}")
        raise SystemExit(1)
    write_jsonl(TRAIN, splits["train"])
    write_jsonl(VAL, splits["val"])
    write_jsonl(TEST, splits["test"])
    summary = split_summary(splits)
    write_json(SPLIT_SUMMARY, summary)
    print(
        f"split: 共 {summary['total']} 条 → train {summary['splits']['train']} / "
        f"val {summary['splits']['val']} / test {summary['splits']['test']}"
    )


def _augment() -> None:
    for path in (TRAIN, VAL, TEST):
        if not Path(path).exists():
            raise SystemExit(f"缺少 {path}，请先跑 split")
    train = read_jsonl(TRAIN)
    val = read_jsonl(VAL)
    test = read_jsonl(TEST)
    forbidden = {
        normalize_key(str(row.get("text", "")))
        for row in (*train, *val, *test)
    }
    augmented, summary = augment_training(train, forbidden, seed=42)
    write_jsonl(TRAIN_AUGMENTED, augmented)
    write_json(AUGMENT_SUMMARY, summary)
    print(
        f"augment: train {summary['input']} 条 → 生成 {summary['generated']} 条变体"
        f"（跳过无变化 {summary['skipped_unchanged']}，碰撞 {summary['skipped_collision']}）"
        f" → {TRAIN_AUGMENTED}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ch10 主题分类离线数据管道")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("collect", help="从 low_confidence_questions 捞真实问题")
    sub.add_parser("generate", help="LLM 照 17 类表造 1100 条模拟问题")
    sub.add_parser("clean", help="规则清洗 + LLM 错别字修补 + 精确去重")
    sub.add_parser("label", help="LLM 照 17 类表预标（断点续跑）")
    sub.add_parser("spotcheck", help="确定性抽 40 条导出人工抽审表")
    sub.add_parser("split", help="多标签迭代分层 80/10/10")
    sub.add_parser("augment", help="规则式增强（只扩训练集）")
    return parser


def main(argv: list[str] | None = None) -> None:
    _reconfigure_stdout()
    args = _build_parser().parse_args(argv)
    if args.command == "collect":
        asyncio.run(_collect())
    elif args.command == "generate":
        asyncio.run(_generate())
    elif args.command == "clean":
        asyncio.run(_clean())
    elif args.command == "label":
        asyncio.run(_label())
    elif args.command == "spotcheck":
        _spotcheck()
    elif args.command == "split":
        _split()
    elif args.command == "augment":
        _augment()
    else:  # pragma: no cover
        raise SystemExit(f"未知命令：{args.command}")


if __name__ == "__main__":
    main()
