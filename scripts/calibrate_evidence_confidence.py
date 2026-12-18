"""用 ch04 评估集校准 evidence_confidence 阈值（不拍脑袋定）。

跑法（Milvus / Ollama / MySQL 就绪；无 CUDA 时加 `RERANK_DEVICE=cpu`）：

    uv run python -m scripts.calibrate_evidence_confidence

对 40 道评估题（34 正例 / 6 负例）跑生产策略 hybrid_rerank，算每题
evidence_confidence，扫描阈值选 Youden J 最大者（并列：FPR 更低优先，
再并列：阈值更高优先）。把选定阈值与混淆矩阵/分桶通过率写到
`eval/results/ch09-confidence-calibration.json` 并打印。

退出码：0 成功且 J > 0；2 成功但 J <= 0（阈值不可分，必须停下报告人）；
1 运行出错。
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from app.rag.confidence import compute_evidence_confidence
from app.rag.query_understanding import build_query_plan
from app.rag.retrieval import Strategy, retrieve
from eval.run_rag_bench import (
    QUERY_PLAN_VERSION,
    load_items,
    load_plan_cache,
    write_plan_cache,
)

OUTPUT_PATH = Path("eval/results/ch09-confidence-calibration.json")


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    tpr: float
    fpr: float
    youden_j: float


def _rate(passed: int, total: int) -> float:
    return passed / total if total else 0.0


def select_threshold(
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    step: float = 0.01,
) -> ThresholdChoice:
    """扫阈值：passed = score >= t；选 max J → min FPR → max threshold。"""
    if len(scores) != len(labels):
        raise ValueError("scores 与 labels 长度不一致")
    positives = [s for s, lab in zip(scores, labels) if lab]
    negatives = [s for s, lab in zip(scores, labels) if not lab]
    count = int(round(1 / step))
    best: ThresholdChoice | None = None
    for i in range(count + 1):
        threshold = round(i * step, 2)
        tpr = _rate(sum(1 for s in positives if s >= threshold), len(positives))
        fpr = _rate(sum(1 for s in negatives if s >= threshold), len(negatives))
        choice = ThresholdChoice(
            threshold=threshold,
            tpr=tpr,
            fpr=fpr,
            youden_j=tpr - fpr,
        )
        if best is None or (
            choice.youden_j,
            -choice.fpr,
            choice.threshold,
        ) > (best.youden_j, -best.fpr, best.threshold):
            best = choice
    assert best is not None  # 至少 threshold=0 一个候选
    return best


def confusion_at(
    rows: Sequence[dict], threshold: float
) -> dict[str, int]:
    positives = [r for r in rows if r["answerable"]]
    negatives = [r for r in rows if not r["answerable"]]
    tp = sum(1 for r in positives if r["score"] >= threshold)
    fn = len(positives) - tp
    fp = sum(1 for r in negatives if r["score"] >= threshold)
    tn = len(negatives) - fp
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def bucket_pass_rates(rows: Sequence[dict], threshold: float) -> dict[str, dict]:
    buckets: dict[str, dict] = {}
    for name in sorted({r["bucket"] for r in rows}):
        subset = [r for r in rows if r["bucket"] == name]
        passed = sum(1 for r in subset if r["score"] >= threshold)
        buckets[name] = {
            "passed": passed,
            "total": len(subset),
            "rate": round(_rate(passed, len(subset)), 4),
        }
    return buckets


async def calibrate() -> dict:
    items = load_items()
    cache = load_plan_cache()
    plans = {}
    missing = False
    for item in items:
        query = item["query"]
        plan = None
        for (_, cached_query), cached_plan in cache.items():
            if cached_query == query:
                plan = cached_plan
                break
        if plan is None:
            print(f"  改写：{query}")
            plan = await build_query_plan(query)
            cache[(QUERY_PLAN_VERSION, query)] = plan
            missing = True
        plans[query] = plan
    if missing:
        write_plan_cache(cache)

    rows = []
    for index, item in enumerate(items, start=1):
        query = item["query"]
        hits = await retrieve(
            query,
            strategy=Strategy.HYBRID_RERANK,
            top_k=10,
            category=item.get("category"),
            plan=plans[query],
        )
        conf = compute_evidence_confidence(hits, threshold=0.0)
        rows.append(
            {
                "id": item["id"],
                "bucket": item["bucket"],
                "answerable": bool(item["answerable"]),
                "score": round(conf.score, 6),
                "top1": round(conf.top1, 6),
                "effective_count": conf.effective_count,
                "margin": round(conf.margin, 6),
            }
        )
        print(f"  [{index}/{len(items)}] {item['id']} score={conf.score:.3f}")

    choice = select_threshold(
        [r["score"] for r in rows],
        [r["answerable"] for r in rows],
    )
    result = {
        "threshold": choice.threshold,
        "tpr": round(choice.tpr, 4),
        "fpr": round(choice.fpr, 4),
        "youden_j": round(choice.youden_j, 4),
        "confusion": confusion_at(rows, choice.threshold),
        "buckets": bucket_pass_rates(rows, choice.threshold),
        "rows": rows,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def _print_report(result: dict) -> None:
    print("=" * 60)
    print(
        f"选定阈值 evidence_confidence >= {result['threshold']:.2f}  "
        f"TPR={result['tpr']:.3f}  FPR={result['fpr']:.3f}  "
        f"Youden J={result['youden_j']:.3f}"
    )
    c = result["confusion"]
    print(
        "混淆矩阵（34 正 / 6 负）："
        f" 正例通过 {c['tp']} 拦截 {c['fn']}；负例通过 {c['fp']} 拦截 {c['tn']}"
    )
    print("分桶通过率：")
    for name, info in result["buckets"].items():
        print(f"  {name}: {info['passed']}/{info['total']} ({info['rate']:.1%})")
    print(f"明细已写：{OUTPUT_PATH}")
    if result["youden_j"] <= 0:
        print(
            "!! 警告：Youden J <= 0，这组信号在当前评估集上不可分；"
            "请停下向用户报告，不要硬定阈值。",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="用 ch04 评估集校准 evidence_confidence 阈值"
    )
    parser.parse_args(argv)
    try:
        result = asyncio.run(calibrate())
    except Exception as exc:  # noqa: BLE001 - 命令行脚本要给清晰报错
        print(f"校准失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    _print_report(result)
    return 0 if result["youden_j"] > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
