"""ch04 四策略检索评估、生成段、负例段与重排阈值标定（spec §13）。

一条命令跑完整套：

    uv run python -m eval.run_rag_bench --case full

分段命令：

    uv run python -m eval.run_rag_bench --case calibrate-rerank
    uv run python -m eval.run_rag_bench --case retrieval
    uv run python -m eval.run_rag_bench --case generation
    uv run python -m eval.run_rag_bench --case negative
    uv run python -m eval.run_rag_bench --case retrieval --limit 10   # 开发期小跑

报告写 `eval/reports/<日期>-ch04-rag.md`，由代码生成，共 8 部分：
环境 / 总表 / 分桶表 / 难度表 / 生成表 / 编造个案 / 结论 / 失败清单。

退出码：0 全部通过；1 有检索失败、重排降级、裁判失败或硬断言失败；
2 数据集或 ground truth 错误。数据集错误**不静默跳过**——报告里少几题
比数字错要危险得多。

真实运行打 Ollama + Milvus + MySQL + 上游模型；单测不 import 本模块。
"""

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pymilvus
from langchain_core.messages import HumanMessage, SystemMessage
from pymilvus import AsyncMilvusClient
from sqlalchemy import select, text

from app.config import settings
from app.db import async_session_factory
from app.llm import get_chat_model
from app.models import KnowledgeChunk
from app.prompts.customer_service import render_system_message
from app.rag.evidence import build_citations, render_evidence
from app.rag.gate import assess_evidence
from app.rag.lifecycle import close_rag_clients, warmup_rag
from app.rag.query_understanding import (
    QUERY_PLAN_VERSION,
    QueryPlan,
    build_query_plan,
)
from app.rag.retrieval import Strategy, retrieve
from app.repositories.faith_cases import list_faith_cases, upsert_faith_case
from app.repositories.low_confidence import count_low_confidence
from app.tools.faq import query_faq
from app.tools.runner import run_tool
from eval.metrics import (
    citation_validity,
    claim_faithfulness,
    mrr_at_k,
    parse_expected,
    recall_at_k,
)
from eval.prompts import (
    FAITH_JUDGE_SYSTEM_PROMPT,
    FaithCheck,
    render_faith_prompt,
)

BENCH_PATH = Path("eval/rag_bench.jsonl")
CACHE_PATH = Path("eval/.cache/query_plans.jsonl")
REPORTS_DIR = Path("eval/reports")

STRATEGIES = (
    Strategy.DENSE,
    Strategy.BM25,
    Strategy.HYBRID,
    Strategy.HYBRID_RERANK,
)
GENERATION_STRATEGIES = (Strategy.HYBRID, Strategy.HYBRID_RERANK)
BUCKETS = ("A_policy", "B_model", "C_colloquial", "D_negative", "E_multi")
DIFFICULTIES = ("easy", "medium", "hard")
REQUIRED_FIELDS = {"id", "bucket", "difficulty", "query", "answerable"}
# 裁判一次要给整段回答逐条判定，3 秒自评超时不够用；但也不能无限等。
JUDGE_TIMEOUT_SECONDS = 60


class BenchDataError(Exception):
    """数据集或 ground truth 不合法——按 spec 退出码 2。"""


@dataclass
class RetrievalRecord:
    hits: list
    elapsed_ms: int
    metrics: dict | None
    degraded: bool = False


@dataclass
class GenerationItem:
    eval_id: str
    strategy: str
    status: str  # answered / refused / not_found / generation_failed / judge_failed / retrieval_failed
    answer: str = ""
    faithfulness: float | None = None
    citation_valid: int = 0
    citation_total: int = 0
    gen_ms: int = 0


@dataclass
class JudgeCase:
    eval_id: str
    strategy: str
    query: str
    claim: str
    supported: bool
    evidence_n: int | None
    reason: str


@dataclass
class GenerationRun:
    items: list[GenerationItem] = field(default_factory=list)
    judge_cases: list[JudgeCase] = field(default_factory=list)
    flagged_ids: set[str] = field(default_factory=set)


@dataclass
class NegativeItem:
    eval_id: str
    status: str  # refused / not_found / answered / error


@dataclass
class NegativeRun:
    items: list[NegativeItem] = field(default_factory=list)
    delta: int = 0
    expected: int = 0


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
    for position, item in enumerate(items, start=1):
        item_id = item.get("id", f"<第 {position} 题>")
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
                    raise BenchDataError(
                        f"{item_id} 的 key 不是 category|questions：{key!r}"
                    )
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


async def missing_tables(names: list[str]) -> list[str]:
    """生成段/负例段要写的表由 `sql/04_schema.sql` 建，缺表就停。

    没有这张表时，写 `faith_cases` / 低置信度池会一路报 SQL 错，
    最后只看到「生成段中断」，不如在开跑前直说该先灌哪个脚本。
    """
    async with async_session_factory() as session:
        existing = set((await session.execute(text("SHOW TABLES"))).scalars().all())
    return [name for name in names if name not in existing]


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


async def run_retrieval(
    items: list[dict], plans: dict[str, QueryPlan]
) -> tuple[dict[tuple[str, str], RetrievalRecord], list[str]]:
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
                failures.append(
                    f"{item['id']}：hybrid_rerank 结果没有重排分（重排降级）"
                )
            records[(item["id"], strategy.value)] = RetrievalRecord(
                hits=hits,
                elapsed_ms=elapsed_ms,
                # 重排降级时 hits 是 hybrid 的顺序，不能拿来算 hybrid_rerank
                # 的指标；失败清单照记，数字留空。
                metrics=None if degraded else _item_metrics(item, hits),
                degraded=degraded,
            )
        print(f"  [{index}/{len(items)}] {item['id']} {item['query']}")

    return records, failures


# ── 生成段 ──


async def run_generation(
    items: list[dict], plans: dict[str, QueryPlan]
) -> tuple[GenerationRun, list[str]]:
    """正例 × hybrid / hybrid_rerank，直接走模型不走 HTTP。"""
    positives = [item for item in items if item["answerable"]]
    run = GenerationRun()
    failures: list[str] = []
    if not positives:
        return run, failures

    model = get_chat_model()
    judge = model.with_structured_output(FaithCheck, method="function_calling")

    for index, item in enumerate(positives, start=1):
        query = item["query"]
        plan = plans[query]
        for strategy in GENERATION_STRATEGIES:
            try:
                hits = await retrieve(
                    query,
                    strategy=strategy,
                    top_k=10,
                    category=item.get("category"),
                    plan=plan,
                )
                # 重排失败时 retrieve 会 fail-open 返回 hybrid 顺序且
                # rerank_score 全为 None；这种数字不能算进 hybrid_rerank。
                if (
                    strategy is Strategy.HYBRID_RERANK
                    and hits
                    and all(hit.rerank_score is None for hit in hits)
                ):
                    failures.append(
                        f"{item['id']} / {strategy.value} 重排降级："
                        "结果没有重排分"
                    )
                    run.items.append(
                        GenerationItem(
                            eval_id=item["id"],
                            strategy=strategy.value,
                            status="retrieval_failed",
                        )
                    )
                    continue
                decision = await assess_evidence(query, hits, model=model)
            except Exception as exc:
                failures.append(
                    f"{item['id']} / {strategy.value} 检索或闸门失败："
                    f"{type(exc).__name__}: {exc}"
                )
                run.items.append(
                    GenerationItem(
                        eval_id=item["id"],
                        strategy=strategy.value,
                        status="retrieval_failed",
                    )
                )
                continue

            if decision.status != "ok":
                run.items.append(
                    GenerationItem(
                        eval_id=item["id"],
                        strategy=strategy.value,
                        status=decision.status,
                    )
                )
                continue

            citations = build_citations(decision.hits)
            evidence_text = render_evidence(citations)
            prompt = (
                f"用户问题：{query}\n\n{evidence_text}\n\n"
                "请依据以上证据回答，用 [n] 标注依据。"
            )

            started = time.perf_counter()
            try:
                message = await model.ainvoke(
                    [render_system_message(), HumanMessage(content=prompt)]
                )
            except Exception as exc:
                failures.append(
                    f"{item['id']} / {strategy.value} 生成失败："
                    f"{type(exc).__name__}: {exc}"
                )
                run.items.append(
                    GenerationItem(
                        eval_id=item["id"],
                        strategy=strategy.value,
                        status="generation_failed",
                        gen_ms=int((time.perf_counter() - started) * 1000),
                    )
                )
                continue
            gen_ms = int((time.perf_counter() - started) * 1000)
            answer = message.text
            valid, citation_count = citation_validity(answer, len(citations))

            try:
                check = await asyncio.wait_for(
                    judge.ainvoke(
                        [
                            SystemMessage(content=FAITH_JUDGE_SYSTEM_PROMPT),
                            HumanMessage(
                                content=render_faith_prompt(query, answer, citations)
                            ),
                        ]
                    ),
                    timeout=JUDGE_TIMEOUT_SECONDS,
                )
                faithfulness = claim_faithfulness(
                    [claim.supported for claim in check.claims]
                )
            except Exception as exc:
                failures.append(
                    f"{item['id']} / {strategy.value} 裁判失败："
                    f"{type(exc).__name__}: {exc}"
                )
                run.items.append(
                    GenerationItem(
                        eval_id=item["id"],
                        strategy=strategy.value,
                        status="judge_failed",
                        answer=answer,
                        citation_valid=valid,
                        citation_total=citation_count,
                        gen_ms=gen_ms,
                    )
                )
                continue

            run.items.append(
                GenerationItem(
                    eval_id=item["id"],
                    strategy=strategy.value,
                    status="answered",
                    answer=answer,
                    faithfulness=faithfulness,
                    citation_valid=valid,
                    citation_total=citation_count,
                    gen_ms=gen_ms,
                )
            )
            for claim in check.claims:
                run.judge_cases.append(
                    JudgeCase(
                        eval_id=item["id"],
                        strategy=strategy.value,
                        query=query,
                        claim=claim.claim,
                        supported=claim.supported,
                        evidence_n=claim.evidence_n,
                        reason=claim.reason,
                    )
                )

            unsupported = [claim for claim in check.claims if not claim.supported]
            if unsupported:
                run.flagged_ids.add(item["id"])
                reason = "；".join(
                    f"{claim.claim}（{claim.reason}）" for claim in unsupported[:3]
                )
                snapshot = [
                    {
                        "n": citation.n,
                        "chunk_id": citation.chunk_id,
                        "section_path": citation.section_path,
                        "question": citation.question,
                        "answer": citation.answer,
                    }
                    for citation in citations
                ]
                try:
                    async with async_session_factory() as session:
                        await upsert_faith_case(
                            session,
                            eval_id=item["id"],
                            bucket=item["bucket"],
                            query=query,
                            strategy=strategy.value,
                            answer=answer,
                            reason=reason,
                            citations=snapshot,
                            judge_model=settings.llm_model or None,
                        )
                except Exception as exc:
                    failures.append(
                        f"{item['id']} / {strategy.value} 写 faith_cases 失败："
                        f"{type(exc).__name__}: {exc}"
                    )
        print(f"  [{index}/{len(positives)}] {item['id']} {query}")

    return run, failures


# ── 负例段：走生产 query_faq 路径 ──


async def _count_low_confidence() -> int:
    async with async_session_factory() as session:
        return await count_low_confidence(session)


async def run_negative(items: list[dict]) -> tuple[NegativeRun, list[str]]:
    negatives = [item for item in items if not item["answerable"]]
    run = NegativeRun(expected=len(negatives))
    failures: list[str] = []
    if not negatives:
        return run, failures

    before = await _count_low_confidence()
    for index, item in enumerate(negatives, start=1):
        outcome = await run_tool(
            query_faq,
            {
                "name": "query_faq",
                "args": {"question": item["query"]},
                "id": f"bench-{item['id']}",
                "type": "tool_call",
            },
            timeout_seconds=settings.rag_tool_timeout_seconds,
            max_retries=0,
        )
        if not outcome.ok:
            status = "error"
            failures.append(f"{item['id']} 负例走了故障：{outcome.content}")
        elif outcome.refused:
            status = "refused"
        elif outcome.not_found:
            status = "not_found"
        else:
            status = "answered"
            failures.append(
                f"{item['id']} 负例没有拒答，返回了：{outcome.content[:120]}"
            )
        run.items.append(NegativeItem(eval_id=item["id"], status=status))
        print(f"  [{index}/{len(negatives)}] {item['id']} {status}")

    after = await _count_low_confidence()
    run.delta = after - before
    if run.delta != run.expected:
        failures.append(f"低置信度池新增 {run.delta} 行，期望 {run.expected} 行")
    return run, failures


# ── 聚合与格式化 ──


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
        rows = [records.get((item["id"], strategy.value)) for item in selected]
        rows = [row for row in rows if row is not None]
        metrics = [
            row.metrics for row in rows if row.metrics and not row.degraded
        ]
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


def _pct(numerator: int | float, denominator: int | float) -> str:
    if not denominator:
        return "—"
    return f"{numerator / denominator * 100:.1f}%"


def _cell(value) -> str:
    """表格单元格：竖线会把 Markdown 表格切碎，换行会断行。"""
    return (
        str(value)
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )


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
    headers = [
        "难度",
        "正例题数",
        "MRR@10 dense",
        "MRR@10 bm25",
        "MRR@10 hybrid",
        "MRR@10 hybrid_rerank",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for difficulty in DIFFICULTIES:
        summary = _summary(
            records,
            items,
            predicate=lambda item, d=difficulty: item["difficulty"] == d,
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


def _generation_rows(run: GenerationRun) -> list[str]:
    headers = [
        "策略",
        "题数",
        "误拒率",
        "生成失败",
        "裁判失败",
        "Faithfulness",
        "引用有效率",
        "至少一条有效引用",
        "平均生成延迟(ms)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for strategy in GENERATION_STRATEGIES:
        rows = [item for item in run.items if item.strategy == strategy.value]
        judged = [item for item in rows if item.status == "answered"]
        answered = [
            item for item in rows if item.status in ("answered", "judge_failed")
        ]
        refused = [item for item in rows if item.status in ("refused", "not_found")]
        generation_failed = [
            item for item in rows if item.status == "generation_failed"
        ]
        judge_failed = [item for item in rows if item.status == "judge_failed"]
        valid = sum(item.citation_valid for item in answered)
        total = sum(item.citation_total for item in answered)
        with_valid = sum(1 for item in answered if item.citation_valid >= 1)
        cells = [
            strategy.value,
            str(len(rows)),
            _pct(len(refused), len(rows)),
            str(len(generation_failed)),
            str(len(judge_failed)),
            _fmt(
                _mean(
                    [
                        item.faithfulness
                        for item in judged
                        if item.faithfulness is not None
                    ]
                )
            ),
            _pct(valid, total),
            _pct(with_valid, len(answered)),
            _fmt(_mean([item.gen_ms for item in answered]), 0),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _sample(cases: list[JudgeCase], target: int) -> list[JudgeCase]:
    """确定性等距抽样；不足 target 时全取。"""
    if len(cases) <= target:
        return list(cases)
    step = len(cases) / target
    return [cases[min(int(index * step), len(cases) - 1)] for index in range(target)]


def _conclusion_lines(
    items: list[dict],
    records: dict[tuple[str, str], RetrievalRecord] | None,
    generation: GenerationRun | None,
    negative: NegativeRun | None,
) -> list[str]:
    lines = ["### 7.1 每桶最优策略（MRR@10）", ""]
    bucket_summaries: dict[str, dict[str, dict]] = {}
    if records is None:
        lines.append("未运行检索段。")
    else:
        for bucket in BUCKETS:
            bucket_summaries[bucket] = _summary(
                records,
                items,
                predicate=lambda item, b=bucket: item["bucket"] == b,
            )
            bucket_items = [item for item in items if item["bucket"] == bucket]
            if not bucket_items:
                continue
            best = max(
                (
                    (strategy.value, bucket_summaries[bucket][strategy.value]["mrr"])
                    for strategy in STRATEGIES
                    if bucket_summaries[bucket][strategy.value]["mrr"] is not None
                ),
                key=lambda pair: pair[1],
                default=None,
            )
            label = f"{bucket}（{len(bucket_items)} 题）"
            if best is None:
                lines.append(f"- {label}：无正例，不计算 MRR")
            else:
                lines.append(f"- {label}：{best[0]}（MRR@10={best[1]:.3f}）")

        total = _summary(records, items)
        dense_mrr = total["dense"]["mrr"]
        for strategy in (Strategy.HYBRID, Strategy.HYBRID_RERANK):
            value = total[strategy.value]["mrr"]
            if dense_mrr is None or value is None:
                continue
            delta = value - dense_mrr
            relative = (
                f"，相对 {delta / dense_mrr * 100:+.1f}%"
                if dense_mrr > 0
                else ""
            )
            lines.append(
                f"- {strategy.value} 相对 dense：MRR@10 "
                f"{value:.3f} − {dense_mrr:.3f} = {delta:+.3f}{relative}"
            )

    lines.extend(["", "### 7.2 验收检查", ""])

    # 验收 1：四策略数字（D_negative 没有正例，不参与 Recall/MRR）。
    positive_buckets = [
        bucket
        for bucket in BUCKETS
        if any(item["bucket"] == bucket and item["answerable"] for item in items)
    ]
    if records is None:
        lines.append("- 验收 1（四策略数字）：未运行检索段。")
    else:
        missing = [
            f"{bucket}/{strategy.value}"
            for bucket in positive_buckets
            for strategy in STRATEGIES
            if bucket_summaries[bucket][strategy.value]["mrr"] is None
        ]
        if missing:
            lines.append(
                "- 验收 1（四策略数字）：未通过 —— 缺少指标：" + "、".join(missing)
            )
        else:
            lines.append(
                "- 验收 1（四策略数字）：通过 —— "
                + "、".join(positive_buckets)
                + f" 共 {len(positive_buckets)} 个有正例的桶均有四策略 "
                "Recall/MRR（D_negative 无正例）。"
            )

    # 验收 2：型号 BM25。
    if records is None:
        lines.append("- 验收 2（型号 BM25）：未运行检索段。")
    else:
        bm25_r10 = bucket_summaries["B_model"]["bm25"]["r10"]
        if bm25_r10 is None:
            lines.append("- 验收 2（型号 BM25）：未通过 —— B_model 没有指标。")
        elif bm25_r10 > 0:
            lines.append(
                f"- 验收 2（型号 BM25）：通过 —— B_model 桶 BM25 "
                f"Recall@10={bm25_r10:.3f} > 0。"
            )
        else:
            lines.append(
                "- 验收 2（型号 BM25）：未通过 —— B_model 桶 BM25 Recall@10=0。"
            )

    # 验收 3：引用有效率（生产默认 hybrid_rerank）。
    if generation is None:
        lines.append("- 验收 3（引用回原文）：未运行生成段。")
    else:
        rows = [
            item
            for item in generation.items
            if item.strategy == Strategy.HYBRID_RERANK.value
            and item.status in ("answered", "judge_failed")
        ]
        valid = sum(item.citation_valid for item in rows)
        total = sum(item.citation_total for item in rows)
        if total == 0:
            lines.append(
                "- 验收 3（引用回原文）：未通过 —— hybrid_rerank 没有产生引用。"
            )
        elif valid > 0:
            lines.append(
                "- 验收 3（引用回原文）：通过 —— hybrid_rerank 引用有效率 "
                f"{valid}/{total} = {valid / total * 100:.1f}% > 0。"
            )
        else:
            lines.append(
                "- 验收 3（引用回原文）：未通过 —— hybrid_rerank 没有有效引用。"
            )

    # 验收 4：负例拒答入池。
    if negative is None:
        lines.append("- 验收 4（负例拒答入池）：未运行负例段。")
    else:
        refused = sum(
            1 for item in negative.items if item.status in ("refused", "not_found")
        )
        passed = refused == len(negative.items) and negative.delta == negative.expected
        verdict = "通过" if passed else "未通过"
        lines.append(
            f"- 验收 4（负例拒答入池）：{verdict} —— "
            f"{refused}/{len(negative.items)} 拒答，"
            f"低置信度池新增 {negative.delta} 行（期望 {negative.expected}）。"
        )
    return lines


# ── 报告 ──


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
    *, chunk_count: int, sha256: str, elapsed_seconds: float, milvus_version: str
) -> list[str]:
    rerank = (
        f"{settings.rerank_model_path}（{settings.rerank_device}）"
        if settings.rerank_model_path
        else "未配置"
    )
    return [
        f"- Milvus：{settings.milvus_uri}，集合 `{settings.milvus_collection}`，"
        f"版本 {milvus_version}",
        f"- pymilvus：{pymilvus.__version__}",
        f"- 嵌入模型：{settings.embed_model}（{settings.embed_dim} 维）",
        f"- 重排模型：{rerank}",
        f"- 生成模型：{settings.llm_model or '未配置'}",
        f"- 数据集：{BENCH_PATH}，sha256 `{sha256}`",
        f"- 知识库 chunk 数：{chunk_count}",
        f"- 运行耗时：{elapsed_seconds:.1f}s",
    ]


async def _faith_lines(generation: GenerationRun | None) -> list[str]:
    if generation is None:
        return ["未运行（依赖生成段）。", ""]

    lines = ["### 6.1 本轮落表（`faith_cases`）", ""]
    flagged = sorted(generation.flagged_ids)
    if not flagged:
        lines.append("本轮没有判出不支持的断言。")
    else:
        async with async_session_factory() as session:
            rows = await list_faith_cases(session, eval_ids=flagged)
        lines.extend(
            [
                "| eval_id | 策略 | query | 不支持断言与理由 | 累计次数 |",
                "|---|---|---|---|---|",
            ]
        )
        for row in rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _cell(row.eval_id),
                        _cell(row.strategy),
                        _cell(row.query),
                        _cell(row.reason),
                        str(row.seen_count),
                    ]
                )
                + " |"
            )
        if len(rows) < len(flagged):
            lines.append("")
            lines.append(
                f"> 有 {len(flagged) - len(rows)} 题的个案没有读回来，"
                "写库失败见失败清单。"
            )

    supported = [case for case in generation.judge_cases if case.supported]
    unsupported = [case for case in generation.judge_cases if not case.supported]
    # 目标 10 条：不支持最多 3 条；不支持不足 3 条时用支持样本补足，
    # 保证人工核对总量仍是 10 条（或全部可抽样本）。
    unsupported_sample = _sample(unsupported, 3)
    supported_target = max(0, 10 - len(unsupported_sample))
    supported_sample = _sample(supported, supported_target)
    sample = supported_sample + unsupported_sample

    lines.extend(["", f"### 6.2 裁判抽样（{len(sample)} 条人工核对）", ""])
    if not sample:
        lines.append("本轮裁判没有产出断言。")
        return lines

    lines.extend(
        [
            "| # | eval_id | 策略 | 断言 | 裁判 | 证据编号 | 理由 | 人工核对 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for index, case in enumerate(sample, start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    _cell(case.eval_id),
                    _cell(case.strategy),
                    _cell(case.claim),
                    "支持" if case.supported else "不支持",
                    f"[{case.evidence_n}]" if case.evidence_n is not None else "—",
                    _cell(case.reason),
                    "待核对",
                ]
            )
            + " |"
        )
    lines.append("")
    sample_note = (
        f"> 抽样：支持 {len(supported_sample)}/{min(supported_target, len(supported))} 条，"
        f"不支持 {len(unsupported_sample)}/{min(3, len(unsupported))} 条，"
        f"共 {len(sample)} 条。"
    )
    if len(unsupported) < 3:
        sample_note += (
            f"本轮裁判只产出 {len(unsupported)} 条不支持断言，"
            "少于目标 3 条，已全部纳入；支持样本相应补足到 10 条。"
        )
    lines.append(
        sample_note
        + "人工结论在验收运行后补入本表与 `dev-notes/ch04.md`，不修改裁判结果。"
    )
    return lines


async def write_report(
    *,
    items: list[dict],
    records: dict[tuple[str, str], RetrievalRecord] | None,
    generation: GenerationRun | None,
    negative: NegativeRun | None,
    failures: list[str],
    chunk_count: int,
    sha256: str,
    elapsed_seconds: float,
    limit: int | None,
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{date.today().isoformat()}-ch04-rag.md"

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
                chunk_count=chunk_count,
                sha256=sha256,
                elapsed_seconds=elapsed_seconds,
                milvus_version=await _server_version(),
            ),
            "",
            "## 2. 总表（检索段，Top-10）",
            "",
        ]
    )
    if records is None:
        lines.extend(["未运行（`--case retrieval`）。", ""])
    else:
        lines.extend([_table(_summary(records, items)), ""])

    lines.extend(["## 3. 分桶表", ""])
    if records is None:
        lines.extend(["未运行（`--case retrieval`）。", ""])
    else:
        for bucket in BUCKETS:
            bucket_items = [item for item in items if item["bucket"] == bucket]
            if not bucket_items:
                continue
            lines.extend(
                [
                    f"### {bucket}（{len(bucket_items)} 题）",
                    "",
                    _table(
                        _summary(
                            records,
                            items,
                            predicate=lambda item, b=bucket: item["bucket"] == b,
                        )
                    ),
                    "",
                ]
            )

    lines.extend(["## 4. 难度表（MRR@10）", ""])
    if records is None:
        lines.extend(["未运行（`--case retrieval`）。", ""])
    else:
        lines.extend([_difficulty_table(records, items), ""])

    lines.extend(["## 5. 生成表", ""])
    if generation is None:
        lines.extend(["未运行（`--case generation`）。", ""])
    else:
        lines.extend(_generation_rows(generation))
        lines.append("")
    if negative is None:
        lines.extend(["- 负例拒答率：未运行（`--case negative`）。", ""])
    else:
        refused = sum(
            1 for item in negative.items if item.status in ("refused", "not_found")
        )
        lines.extend(
            [
                f"- 负例拒答率（生产 `query_faq` 路径）："
                f"{refused}/{len(negative.items)} = "
                f"{_pct(refused, len(negative.items))}；"
                f"本次运行低置信度池新增 {negative.delta} 行"
                f"（期望 {negative.expected}）。",
                "",
            ]
        )

    lines.extend(["## 6. 编造个案", ""])
    lines.extend(await _faith_lines(generation))

    lines.extend(["", "## 7. 结论", ""])
    lines.extend(_conclusion_lines(items, records, generation, negative))
    lines.extend(["", "## 8. 失败清单", ""])
    if failures:
        lines.extend(f"- {_cell(failure)}" for failure in failures)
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
        required: list[str] = []
        if args.case in ("generation", "full"):
            required.append("faith_cases")
        if args.case in ("negative", "full"):
            required.append("low_confidence_questions")
        if required:
            try:
                missing = await missing_tables(required)
            except Exception as exc:
                print(f"数据库读取失败：{type(exc).__name__}: {exc}")
                return 2
            if missing:
                print(
                    "缺少表：" + "、".join(missing) + "。请先人工执行：\n"
                    "  mysql -h 192.168.172.130 -u root -p "
                    "--default-character-set=utf8mb4 < sql/04_schema.sql"
                )
                return 2

        try:
            index, chunk_count = await load_chunk_index()
        except Exception as exc:
            print(f"知识库读取失败：{type(exc).__name__}: {exc}")
            return 2
        problems = validate_ground_truth(items, index)
        if problems:
            print("\nground truth 校验失败（退出码 2，不静默跳过）：")
            for problem in problems:
                print(f"  ✗ {problem}")
            return 2

        # 先把嵌入与重排模型拉起来：否则单跑 `--case negative` 时第一题
        # 会把 Ollama 冷启动（实测 15s+）算进 query_faq 的 15s 工具超时。
        print("预热嵌入与重排模型…")
        await warmup_rag()

        plans = await build_plans(selected, refresh=args.refresh_plans)
        records = None
        generation = None
        negative = None

        if args.case in ("full", "calibrate-rerank"):
            calibration_failures = await calibrate_rerank(selected, plans)
            # spec §13.6：标定只打印，不阻断。单题标定失败不能把
            # `--case full` 的退出码拖成 1，否则一次抖动就否定整轮。
            if calibration_failures:
                print("\n标定段告警（不计入退出码）：")
                for failure in calibration_failures:
                    print(f"  ! {failure}")

        if args.case in ("retrieval", "full"):
            print("\n" + "=" * 60)
            print("retrieval：四策略 × 全部题目")
            print("=" * 60)
            records, retrieval_failures = await run_retrieval(selected, plans)
            failures.extend(retrieval_failures)

        if args.case in ("generation", "full"):
            print("\n" + "=" * 60)
            print("generation：正例 × hybrid / hybrid_rerank")
            print("=" * 60)
            try:
                generation, generation_failures = await run_generation(
                    selected, plans
                )
                failures.extend(generation_failures)
            except Exception as exc:
                failures.append(f"生成段中断：{type(exc).__name__}: {exc}")

        if args.case in ("negative", "full"):
            print("\n" + "=" * 60)
            print("negative：负例 × 生产 query_faq 路径")
            print("=" * 60)
            try:
                negative, negative_failures = await run_negative(selected)
                failures.extend(negative_failures)
            except Exception as exc:
                failures.append(f"负例段中断：{type(exc).__name__}: {exc}")

        if records is not None or generation is not None or negative is not None:
            report = await write_report(
                items=selected,
                records=records,
                generation=generation,
                negative=negative,
                failures=failures,
                chunk_count=chunk_count,
                sha256=dataset_sha256(),
                elapsed_seconds=time.perf_counter() - started,
                limit=args.limit,
            )
            print(f"\n报告：{report}")

        if failures:
            print(f"\n失败项（{len(failures)}）：")
            for failure in failures:
                print(f"  ✗ {failure}")
            return 1
        print("\n结论：全部通过")
        return 0
    finally:
        await close_rag_clients()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
