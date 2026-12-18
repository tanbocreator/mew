"""ch09 自动化评估流水线：复用 ch04 评估集与指标，跑生产路径落 eval_runs。

每轮跑：
- 检索段：40 道评估题各跑一次生产策略 `hybrid_rerank`，对 34 道可答题算
  Recall@1/3/5/10 与 MRR@10 均值；
- 生成段：34 道可答题按 ch04 口径（证据 → 闸门 → 生成 → 裁判 claim 支持）
  算平均 Faithfulness（被闸门拒答的题不计入均值，同 ch04 报告口径）；
- 写一行 `eval_runs`（triggered_by / dataset_size / metrics）。

任一卷题失败（检索异常 / 生成或裁判异常 / 无任何可评估结果）→ 抛
`EvalRoundError`，**不写表**（半截数据的趋势线会误导判断）。

手动跑一轮：`uv run python -m eval.run_eval_pipeline --manual`
定时由 `app.eval_scheduler` 调 `run_round("定时")`。
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from app.db import async_session_factory
from app.llm import get_chat_model
from app.prompts.customer_service import render_system_message
from app.rag.evidence import build_citations, render_evidence
from app.rag.gate import assess_evidence
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk, Strategy, retrieve
from app.repositories.eval_runs import insert_eval_run
from eval.metrics import claim_faithfulness, mrr_at_k, parse_expected, recall_at_k
from eval.prompts import FAITH_JUDGE_SYSTEM_PROMPT, FaithCheck, render_faith_prompt
from eval.run_rag_bench import build_plans, load_items

logger = logging.getLogger(__name__)

RECALL_KS = (1, 3, 5, 10)
JUDGE_TIMEOUT_SECONDS = 60.0


class EvalRoundError(RuntimeError):
    """一轮评估失败；`failures` 是逐题失败清单。"""

    def __init__(self, failures: list[str]) -> None:
        self.failures = list(failures)
        super().__init__("；".join(self.failures))


@dataclass(frozen=True)
class EvalRoundResult:
    run_id: int
    triggered_by: str
    dataset_size: int
    metrics: dict


async def _faithfulness_for_item(
    item: dict, hits: list[RetrievedChunk]
) -> float | None:
    """ch04 生成口径的单题 Faithfulness；闸门拒答返回 None（不计入均值）。"""
    query = item["query"]
    if hits and all(hit.rerank_score is None for hit in hits):
        raise RuntimeError("hybrid_rerank 重排降级：结果没有重排分")
    model = get_chat_model()
    decision = await assess_evidence(query, hits, model=model)
    if decision.status != "ok":
        return None
    citations = build_citations(decision.hits)
    evidence_text = render_evidence(citations)
    prompt = (
        f"用户问题：{query}\n\n{evidence_text}\n\n"
        "请依据以上证据回答，用 [n] 标注依据。"
    )
    message = await model.ainvoke(
        [render_system_message(), HumanMessage(content=prompt)]
    )
    judge = model.with_structured_output(
        FaithCheck, method="function_calling"
    )
    check = await asyncio.wait_for(
        judge.ainvoke(
            [
                SystemMessage(content=FAITH_JUDGE_SYSTEM_PROMPT),
                HumanMessage(
                    content=render_faith_prompt(
                        query, message.text, citations
                    )
                ),
            ]
        ),
        timeout=JUDGE_TIMEOUT_SECONDS,
    )
    return claim_faithfulness([claim.supported for claim in check.claims])


async def run_round(
    triggered_by: str,
    *,
    session_factory=None,
    items: list[dict] | None = None,
    plans: dict[str, QueryPlan] | None = None,
    retrieve_fn: Callable[..., Awaitable[list[RetrievedChunk]]] | None = None,
    faithfulness_fn: Callable[
        [dict, list[RetrievedChunk]], Awaitable[float | None]
    ]
    | None = None,
) -> EvalRoundResult:
    """跑一轮评估并写 eval_runs；任何失败抛 EvalRoundError 且不写表。"""
    if items is None:
        items = load_items()
    if plans is None:
        plans = await build_plans(items, refresh=False)
    retrieve_fn = retrieve_fn or retrieve
    faithfulness_fn = faithfulness_fn or _faithfulness_for_item

    failures: list[str] = []
    hits_by_item: list[tuple[dict, list[RetrievedChunk]]] = []
    for item in items:
        query = item["query"]
        try:
            hits = await retrieve_fn(
                query,
                strategy=Strategy.HYBRID_RERANK,
                top_k=10,
                category=item.get("category"),
                plan=plans.get(query) if plans else None,
            )
        except Exception as exc:  # noqa: BLE001 - 收集失败清单后整轮失败
            failures.append(
                f"{item.get('id')} 检索失败：{type(exc).__name__}: {exc}"
            )
            hits_by_item.append((item, []))
            continue
        if hits and all(hit.rerank_score is None for hit in hits):
            failures.append(
                f"{item.get('id')} hybrid_rerank 重排降级：结果没有重排分"
            )
        hits_by_item.append((item, hits))
    if failures:
        raise EvalRoundError(failures)

    positives = [
        (item, hits)
        for item, hits in hits_by_item
        if item.get("answerable")
    ]
    if not positives:
        raise EvalRoundError(["评估集没有可答题（answerable=true）"])

    metric_values: dict[str, list[float]] = {
        **{f"recall_at_{k}": [] for k in RECALL_KS},
        "mrr_at_10": [],
    }
    for item, hits in positives:
        expected = parse_expected(item)
        for k in RECALL_KS:
            metric_values[f"recall_at_{k}"].append(
                recall_at_k(hits, expected, k)
            )
        metric_values["mrr_at_10"].append(mrr_at_k(hits, expected, 10))

    faith_values: list[float] = []
    for item, hits in positives:
        try:
            value = await faithfulness_fn(item, hits)
        except Exception as exc:  # noqa: BLE001 - 生成/裁判失败整轮失败
            failures.append(
                f"{item.get('id')} 生成/裁判失败：{type(exc).__name__}: {exc}"
            )
            continue
        if value is not None:
            faith_values.append(float(value))
    if failures:
        raise EvalRoundError(failures)
    if not faith_values:
        raise EvalRoundError(
            ["没有任何可答题产出 Faithfulness（全部被拒答或失败）"]
        )

    metrics: dict[str, float] = {}
    for key, values in metric_values.items():
        metrics[key] = round(sum(values) / len(values), 4)
    metrics["faithfulness"] = round(
        sum(faith_values) / len(faith_values), 4
    )

    factory = session_factory or async_session_factory
    async with factory() as session:
        run_id = await insert_eval_run(
            session,
            triggered_by=triggered_by,
            dataset_size=len(items),
            metrics=metrics,
        )
    return EvalRoundResult(
        run_id=run_id,
        triggered_by=triggered_by,
        dataset_size=len(items),
        metrics=metrics,
    )


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="ch09 自动化评估流水线（手动跑一轮）"
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="手动触发一轮评估并写 eval_runs",
    )
    args = parser.parse_args(argv)
    if not args.manual:
        print("用法：uv run python -m eval.run_eval_pipeline --manual 即可", file=sys.stderr)
        return 2

    try:
        result = asyncio.run(run_round("手动"))
    except Exception as exc:  # noqa: BLE001 - CLI 输出清晰失败
        print(f"评估失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"评估完成：eval_run_id={result.run_id} triggered_by={result.triggered_by}")
    print(f"数据集条数：{result.dataset_size}")
    for key, value in result.metrics.items():
        print(f"  {key}: {value:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
