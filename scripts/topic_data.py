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
    CleanedBatch,
    GeneratedQuestions,
    render_clean_input,
    render_generate_input,
)
from app.topics.text_clean import clean_rules
from topic_ml.clean import clean_records, dedupe_records, normalize_key
from topic_ml.generate import build_generation_buckets, generate_all
from topic_ml.io import write_json, write_jsonl, read_jsonl
from topic_ml.paths import CLEANED, CLEAN_SUMMARY, RAW_REAL, RAW_SYNTHETIC
from topic_ml.split import ACCEPTANCE_SEEDS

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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ch10 主题分类离线数据管道")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("collect", help="从 low_confidence_questions 捞真实问题")
    sub.add_parser("generate", help="LLM 照 17 类表造 1100 条模拟问题")
    sub.add_parser("clean", help="规则清洗 + LLM 错别字修补 + 精确去重")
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
    else:  # pragma: no cover
        raise SystemExit(f"未知命令：{args.command}")


if __name__ == "__main__":
    main()
