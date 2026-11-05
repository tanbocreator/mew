"""ch04 检索评估与重排阈值标定（spec §13.3 / §13.6）。

这一步只跑**检索段**：四策略（dense / bm25 / hybrid / hybrid_rerank）
在 40 题上各跑 Top-10，算 Recall@1/3/5/10 与 MRR@10，按总表、桶、
难度聚合，写 Markdown 报告。生成段与负例段在 Task 18 补上，这里先占位。

运行方式（**打真 Ollama + Milvus + MySQL + 上游改写模型**）：

    uv run python -m eval.run_rag_bench --case retrieval
    uv run python -m eval.run_rag_bench --case calibrate-rerank
    uv run python -m eval.run_rag_bench --case full
    uv run python -m eval.run_rag_bench --case retrieval --limit 10   # 开发期小跑

退出码：0 全部通过；1 有检索失败/重排降级；2 数据集或 ground truth 错误。
数据集错误**不静默跳过**——报告里少几题比数字错要危险得多。

`--limit` 只用于开发：报告标题会标注「部分运行」，不能当验收报告。
"""

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pymilvus
from pymilvus import AsyncMilvusClient
from sqlalchemy import select

from app.config import settings
from app.db import async_session_factory
from app.models import KnowledgeChunk
from app.rag.lifecycle import close_rag_clients
from app.rag.query_understanding import (
    QUERY_PLAN_VERSION,
    QueryPlan,
    build_query_plan,
)
from app.rag.retrieval import Strategy, retrieve
from eval.metrics import mrr_at_k, parse_expected, recall_at_k

BENCH_PATH = Path("eval/rag_bench.jsonl")
CACHE_PATH = Path("eval/.cache/query_plans.jsonl")
REPORTS_DIR = Path("eval/reports")

STRATEGIES = (
    Strategy.DENSE,
    Strategy.BM25,
    Strategy.HYBRID,
    Strategy.HYBRID_RERANK,
)
BUCKETS = ("A_policy", "B_model", "C_colloquial", "D_negative", "E_multi")
DIFFICULTIES = ("easy", "medium", "hard")
REQUIRED_FIELDS = {"id", "bucket", "difficulty", "query", "answerable"}


class BenchDataError(Exception):
    """数据集或 ground truth 不合法——按 spec 退出码 2。"""


@dataclass
class RetrievalRecord:
    hits: list
    elapsed_ms: int
    metrics: dict | None
    degraded: bool = False


# ── 数据集 ──


def load_items() -> list[dict]:
    if not BENCH_PATH.exists():
        raise BenchDataError(f"找不到数据集：{BENCH_PATH}")

    items = []
    for lineno, line in enumerate(
        BENCH_PATH.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise BenchDataError(f"第 {lineno} 行不是合法 JSON：{exc}") from exc
    if not items:
        raise BenchDataError("数据集是空的")
    return items


def validate_structure(items: list[dict]) -> None:
    seen: set[str] = set()
    for item in items:
        item_id = item.get("id", f"<第 {len(seen) + 1} 题>")
        missing = REQUIRED_FIELDS - set(item)
        if missing:
            raise BenchDataError(f"{item_id} 缺字段：{sorted(missing)}")
        if item_id in seen:
            raise BenchDataError(f"id 重复：{item_id}")
        seen.add(item_id)
        if item["bucket"] not in BUCKETS:
            raise BenchDataError(f"{item_id} 的 bucket 未知：{item['bucket']}")
        if item["difficulty"] not in DIFFICULTIES:
            raise BenchDataError(
                f"{item_id} 的 difficulty 未知：{item['difficulty']}"
            )
        if item["answerable"]:
            if not item.get("expected_evidence"):
                raise BenchDataError(f"正例 {item_id} 缺 expected_evidence")
            for evidence in item["expected_evidence"]:
                key = evidence.get("key", "")
                if "|" not in key:
                    raise BenchDataError(f"{item_id} 的 key 不是 category|questions：{key!r}")
                if not evidence.get("contains"):
                    raise BenchDataError(f"{item_id} 的 {key!r} 缺 contains")
        elif item.get("expected_evidence"):
            raise BenchDataError(f"负例 {item_id} 不该有 expected_evidence")


async def load_chunk_index() -> tuple[dict[str, list[KnowledgeChunk]], int]:
    async with async_session_factory() as session:
        rows = list(await session.scalars(select(KnowledgeChunk)))
    index: dict[str, list[KnowledgeChunk]] = defaultdict(list)
    for row in rows:
        index[f"{row.category}|{row.questions}"].append(row)
    return index, len(rows)


def validate_ground_truth(
    items: list[dict], index: dict[str, list[KnowledgeChunk]]
) -> list[str]:
    """任一 key 缺失或 contains 命中不了 → 收集清单，调用方退出码 2。"""
    problems: list[str] = []
    for item in items:
        if not item["answerable"]:
            continue
        for evidence in parse_expected(item):
            candidates = index.get(evidence.key, [])
            if not candidates:
                problems.append(f"{item['id']}：知识库没有 chunk {evidence.key!r}")
                continue
            for token in evidence.contains:
                if not any(
                    token in row.answer or token in row.questions
                    for row in candidates
                ):
                    problems.append(
                        f"{item['id']}：{evidence.key!r} 的 chunk 里找不到 {token!r}"
                    )
    return problems


def dataset_sha256() -> str:
    return hashlib.sha256(BENCH_PATH.read_bytes()).hexdigest()


# ── 改写缓存：四种策略共用同一份 plan ──


def load_plan_cache() -> dict[tuple[int, str], QueryPlan]:
    if not CACHE_PATH.exists():
        return {}
    cache: dict[tuple[int, str], QueryPlan] = {}
    for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            version = int(data["version"])
            query = data["query"]
            plan = QueryPlan(
                canonical=data["canonical"],
                keywords=list(data.get("keywords") or []),
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue  # 缓存坏了就重算，不值得让整轮评估失败
        cache[(version, query)] = plan
    return cache


def write_plan_cache(cache: dict[tuple[int, str], QueryPlan]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for (version, query), plan in cache.items():
        lines.append(
            json.dumps(
                {
                    "version": version,
                    "query": query,
                    "canonical": plan.canonical,
                    "keywords": plan.keywords,
                },
                ensure_ascii=False,
            )
        )
    CACHE_PATH.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


async def build_plans(items: list[dict], *, refresh: bool) -> dict[str, QueryPlan]:
    """每题一份 plan；同一句 query 只改写一次，四种策略共用同一份。

    对比只允许变检索策略——改写各跑各的会把这层差异混进去。
    """
    cache = {} if refresh else load_plan_cache()
    plans: dict[str, QueryPlan] = {}
    for query in dict.fromkeys(item["query"] for item in items):
        cached = cache.get((QUERY_PLAN_VERSION, query))
        if cached is None:
            print(f"  改写：{query}")
            cached = await build_query_plan(query)
            cache[(QUERY_PLAN_VERSION, query)] = cached
        plans[query] = cached
    write_plan_cache(cache)
    return plans


# ── 检索段 ──


def _item_metrics(item: dict, hits: list) -> dict | None:
    expected = parse_expected(item)
    if not expected:
        return None
    return {
        "r1": recall_at_k(hits, expected, 1),
        "r3": recall_at_k(hits, expected, 3),
        "r5": recall_at_k(hits, expected, 5),
        "r10": recall_at_k(hits, expected, 10),
        "mrr": mrr_at_k(hits, expected, 10),
    }


async def run_retrieval(items: list[dict], plans: dict[str, QueryPlan]) -> tuple[
    dict[tuple[str, str], RetrievalRecord], list[str]
]:
    records: dict[tuple[str, str], RetrievalRecord] = {}
    failures: list[str] = []

    for index, item in enumerate(items, start=1):
        plan = plans[item["query"]]
        for strategy in STRATEGIES:
            started = time.perf_counter()
            try:
                hits = await retrieve(
                    item["query"],
                    strategy=strategy,
                    top_k=10,
                    category=item.get("category"),
                    plan=plan,
                )
            except Exception as exc:  # 真服务：单题失败不该拖垮整轮
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                failures.append(
                    f"{item['id']} / {strategy.value} 检索失败：{type(exc).__name__}: {exc}"
                )
                records[(item["id"], strategy.value)] = RetrievalRecord(
                    hits=[], elapsed_ms=elapsed_ms, metrics=None
                )
                continue

            elapsed_ms = int((time.perf_counter() - started) * 1000)
            degraded = (
                strategy is Strategy.HYBRID_RERANK
                and bool(hits)
                and all(hit.rerank_score is None for hit in hits)
            )
            if degraded:
                failures.append(f"{item['id']}：hybrid_rerank 结果没有重排分（重排降级）")
            records[(item["id"], strategy.value)] = RetrievalRecord(
                hits=hits,
                elapsed_ms=elapsed_ms,
                metrics=_item_metrics(item, hits),
                degraded=degraded,
            )
        print(f"  [{index}/{len(items)}] {item['id']} {item['query']}")

    return records, failures


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _summary(
    records: dict[tuple[str, str], RetrievalRecord],
    items: list[dict],
    predicate=None,
) -> dict[str, dict]:
    """按策略聚合；没有 ground truth 的负例不参与指标，但延迟照算。"""
    summary: dict[str, dict] = {}
    selected = [item for item in items if predicate is None or predicate(item)]
    for strategy in STRATEGIES:
        rows = [
            records.get((item["id"], strategy.value)) for item in selected
        ]
        rows = [row for row in rows if row is not None]
        metrics = [row.metrics for row in rows if row.metrics]
        summary[strategy.value] = {
            "n": len(metrics),
            "r1": _mean([m["r1"] for m in metrics]),
            "r3": _mean([m["r3"] for m in metrics]),
            "r5": _mean([m["r5"] for m in metrics]),
            "r10": _mean([m["r10"] for m in metrics]),
            "mrr": _mean([m["mrr"] for m in metrics]),
            "latency": _mean([row.elapsed_ms for row in rows]),
        }
    return summary


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _table(summary: dict[str, dict], *, latency: bool = True) -> str:
    headers = ["策略", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR@10"]
    if latency:
        headers.append("平均延迟(ms)")
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for strategy, row in summary.items():
        cells = [
            strategy,
            _fmt(row["r1"]),
            _fmt(row["r3"]),
            _fmt(row["r5"]),
            _fmt(row["r10"]),
            _fmt(row["mrr"]),
        ]
        if latency:
            cells.append(_fmt(row["latency"], 0))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _difficulty_table(
    records: dict[tuple[str, str], RetrievalRecord], items: list[dict]
) -> str:
    headers = ["难度", "题数", *[s.value for s in STRATEGIES]]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for difficulty in DIFFICULTIES:
        summary = _summary(
            records, items, predicate=lambda item, d=difficulty: item["difficulty"] == d
        )
        positives = [
            item
            for item in items
            if item["difficulty"] == difficulty and item["answerable"]
        ]
        cells = [difficulty, str(len(positives))]
        cells.extend(_fmt(summary[s.value]["mrr"]) for s in STRATEGIES)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


async def _server_version() -> str:
    client = None
    try:
        client = AsyncMilvusClient(
            uri=settings.milvus_uri, token=settings.milvus_token
        )
        return str(await client.get_server_version())
    except Exception as exc:
        return f"unknown（{type(exc).__name__}）"
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass


def _environment_lines(
    *, chunk_count: int, sha256: str, elapsed_seconds: float
) -> list[str]:
    rerank = (
        f"{settings.rerank_model_path}（{settings.rerank_device}）"
        if settings.rerank_model_path
        else "未配置"
    )
    return [
        f"- Milvus：{settings.milvus_uri}，集合 `{settings.milvus_collection}`",
        f"- pymilvus：{pymilvus.__version__}",
        f"- 嵌入模型：{settings.embed_model}（{settings.embed_dim} 维）",
        f"- 重排模型：{rerank}",
        f"- 生成模型：{settings.llm_model or '未配置'}",
        f"- 数据集：{BENCH_PATH}，sha256 `{sha256}`",
        f"- 知识库 chunk 数：{chunk_count}",
        f"- 运行耗时：{elapsed_seconds:.1f}s",
    ]


def write_report(
    *,
    items: list[dict],
    records: dict[tuple[str, str], RetrievalRecord],
    failures: list[str],
    chunk_count: int,
    sha256: str,
    elapsed_seconds: float,
    limit: int | None,
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{date.today().isoformat()}-ch04-rag.md"

    total = _summary(records, items)
    lines = [
        f"# ch04 RAG 评估报告（{date.today().isoformat()}）",
        "",
    ]
    if limit:
        lines.extend(
            [
                f"> **部分运行（前 {limit} 题），不能作为验收报告。**",
                "",
            ]
        )
    lines.extend(
        [
            "## 1. 环境",
            "",
            *_environment_lines(
                chunk_count=chunk_count, sha256=sha256, elapsed_seconds=elapsed_seconds
            ),
            "",
            "## 2. 总表（检索段，Top-10）",
            "",
            _table(total),
            "",
            "## 3. 分桶表（MRR@10 与 Recall）",
            "",
        ]
    )
    for bucket in BUCKETS:
        bucket_items = [item for item in items if item["bucket"] == bucket]
        if not bucket_items:
            continue
        lines.extend(
            [
                f"### {bucket}（{len(bucket_items)} 题）",
                "",
                _table(_summary(records, items, predicate=lambda item, b=bucket: item["bucket"] == b)),
                "",
            ]
        )
    lines.extend(
        [
            "## 4. 难度表（MRR@10）",
            "",
            _difficulty_table(records, items),
            "",
            "## 5. 生成段",
            "",
            "未运行（`--case generation` 由 Task 18 实现）。",
            "",
            "## 6. 编造个案",
            "",
            "未运行（依赖生成段）。",
            "",
            "## 7. 结论",
            "",
            "待生成段跑完后补：每桶最优策略、混合/重排相对 dense 的提升、未达标项。",
            "",
            "## 8. 失败清单",
            "",
        ]
    )
    if failures:
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("无。")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ── 重排阈值标定 ──


async def calibrate_rerank(items: list[dict], plans: dict[str, QueryPlan]) -> list[str]:
    """收集 top-1 重排分，只打印建议，不改 `.env`、不阻断。"""
    print("\n" + "=" * 60)
    print("calibrate-rerank：top-1 重排分分布")
    print("=" * 60)

    failures: list[str] = []
    positive_scores: list[tuple[str, float]] = []
    negative_scores: list[tuple[str, float]] = []

    for item in items:
        try:
            hits = await retrieve(
                item["query"],
                strategy=Strategy.HYBRID_RERANK,
                top_k=1,
                category=item.get("category"),
                plan=plans[item["query"]],
            )
        except Exception as exc:
            failures.append(
                f"{item['id']} 标定检索失败：{type(exc).__name__}: {exc}"
            )
            continue
        score = hits[0].rerank_score if hits else None
        if score is None:
            print(f"  {item['id']}：无 top-1 重排分（无命中或重排降级）")
            continue
        target = positive_scores if item["answerable"] else negative_scores
        target.append((item["id"], score))
        print(f"  {item['id']} {'正例' if item['answerable'] else '负例'}：{score:.4f}")

    print("\n当前阈值：rag_rerank_min_score =", settings.rag_rerank_min_score)
    if positive_scores and negative_scores:
        positive_min = min(score for _, score in positive_scores)
        negative_max = max(score for _, score in negative_scores)
        print(f"正例最低分：{positive_min:.4f}")
        print(f"负例最高分：{negative_max:.4f}")
        if positive_min > negative_max:
            print(f"建议阈值（中点）：{(positive_min + negative_max) / 2:.4f}")
        else:
            print("不可分，建议阈值 0，只靠自评。")
    else:
        print("样本不足（正例或负例没有可用的重排分），本轮不给建议。")

    return failures


# ── CLI ──


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="ch04 四策略检索评估与重排标定")
    parser.add_argument(
        "--case",
        choices=["retrieval", "generation", "negative", "calibrate-rerank", "full"],
        default="full",
        help="跑哪一段（默认 full）",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="只跑前 N 题（仅开发用）"
    )
    parser.add_argument(
        "--refresh-plans", action="store_true", help="忽略改写缓存，重新改写"
    )
    args = parser.parse_args()

    try:
        items = load_items()
        validate_structure(items)
    except BenchDataError as exc:
        print(f"数据集错误：{exc}")
        return 2

    selected = items[: args.limit] if args.limit else items
    print(f"数据集：{len(items)} 题，本次评估 {len(selected)} 题")
    if args.limit:
        print("⚠️ 部分运行，报告不能作为验收报告")

    started = time.perf_counter()
    failures: list[str] = []
    try:
        index, chunk_count = await load_chunk_index()
        problems = validate_ground_truth(items, index)
        if problems:
            print("\nground truth 校验失败（退出码 2，不静默跳过）：")
            for problem in problems:
                print(f"  ✗ {problem}")
            return 2

        plans = await build_plans(selected, refresh=args.refresh_plans)

        if args.case in ("full", "calibrate-rerank"):
            failures.extend(await calibrate_rerank(selected, plans))

        if args.case in ("retrieval", "full"):
            print("\n" + "=" * 60)
            print("retrieval：四策略 × 40 题")
            print("=" * 60)
            records, retrieval_failures = await run_retrieval(selected, plans)
            failures.extend(retrieval_failures)
            report = write_report(
                items=selected,
                records=records,
                failures=failures,
                chunk_count=chunk_count,
                sha256=dataset_sha256(),
                elapsed_seconds=time.perf_counter() - started,
                limit=args.limit,
            )
            print(f"\n报告：{report}")
        else:
            records = {}

        if args.case in ("generation", "negative", "full"):
            print(
                "\n生成段与负例段尚未实现（Task 18）；本轮不产生这两段的数字。"
            )

        if failures:
            print(f"\n失败项（{len(failures)}）：")
            for failure in failures:
                print(f"  ✗ {failure}")
            return 1
        print("\n结论：检索段通过")
        return 0
    finally:
        await close_rag_clients()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
