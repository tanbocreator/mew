"""ch10 真实验收：数据 QA / 评测报告 / 多标签命中 / 旁路批量归类与分布页。

运行：
    uv run python -m eval.run_ch10_eval --case data
    uv run python -m eval.run_ch10_eval --case metrics
    uv run python -m eval.run_ch10_eval --case multi-label
    uv run python -m eval.run_ch10_eval --case batch
    uv run python -m eval.run_ch10_eval --case all

前置：
- `data` / `metrics` 零上游，只读本地产物（data/topic/ 与 eval/results/、eval/reports/）；
- `multi-label` 需要推理服务在 TOPICS_SERVICE_URL（默认 127.0.0.1:9103）；
- `batch` 需要推理服务 + 主应用 http://localhost:8000 + MySQL。
"""

import argparse
import asyncio
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx
from sqlalchemy import func, select

from app.config import settings
from app.db import async_session_factory, engine
from app.models import LowConfidenceQuestion, TopicClassification
from app.topics.taxonomy import LABELS, validate_labels
from topic_ml.clean import normalize_key
from topic_ml.io import read_json, read_jsonl
from topic_ml.paths import (
    ERROR_REVIEW_REPORT,
    LABELED,
    SPOTCHECK_REPORT,
    SPLIT_SUMMARY,
    SPLITS_DIR,
    TEST,
    TRAIN,
    TRAIN_AUGMENTED,
    VAL,
)
from topic_ml.split import ACCEPTANCE_SEEDS

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / "eval" / "results" / "ch10-topic-classifier.json"
REPORTS_DIR = ROOT / "eval" / "reports"


class EvalFailure(RuntimeError):
    pass


def _check(condition, message: str) -> None:
    if not condition:
        raise EvalFailure(message)


def _reconfigure_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8")


def _case_data() -> None:
    _check(Path(LABELED).exists(), f"缺少 {LABELED}")
    labeled = read_jsonl(LABELED)
    origins = Counter(row.get("origin") for row in labeled)
    synthetic = [row for row in labeled if row.get("origin") == "synthetic"]
    _check(origins.get("synthetic", 0) >= 1100, f"synthetic 不足 1100：{origins}")
    _check(origins.get("real", 0) >= 1, f"缺少 real：{origins}")
    _check(origins.get("acceptance", 0) == 6, f"acceptance 应为 6：{origins}")
    buckets = Counter(str(row.get("bucket", "")) for row in synthetic)
    single = sum(v for k, v in buckets.items() if k.startswith("single:"))
    multi_bucket = sum(v for k, v in buckets.items() if k.startswith("multi:"))
    boundary = sum(v for k, v in buckets.items() if k.startswith("boundary:"))
    _check(single == 850, f"单标签配额应 850，实得 {single}")
    _check(multi_bucket == 200, f"多标签配额应 200，实得 {multi_bucket}")
    _check(boundary == 50, f"边界硬例应 50，实得 {boundary}")
    covered = set()
    multi_count = 0
    for row in labeled:
        canonical = validate_labels(row["labels"])
        _check(canonical == sorted(row["labels"], key=LABELS.index), f"标签未按序：{row['id']}")
        covered.update(canonical)
        if len(canonical) >= 2:
            multi_count += 1
    _check(covered == set(LABELS), f"类目覆盖不全：{set(LABELS) - covered}")
    _check(multi_count >= 200, f"多标签条数不足 200：{multi_count}")

    splits = {}
    for name, path in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        _check(Path(path).exists(), f"缺少 {path}")
        splits[name] = read_jsonl(path)
    ids = {name: {str(r["id"]) for r in rows} for name, rows in splits.items()}
    texts = {
        name: {normalize_key(str(r["text"])) for r in rows}
        for name, rows in splits.items()
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        _check(not (ids[left] & ids[right]), f"{left}/{right} id 泄漏")
        _check(not (texts[left] & texts[right]), f"{left}/{right} 文本泄漏")
    for name, rows in splits.items():
        labels_in_split = {label for row in rows for label in row["labels"]}
        _check(labels_in_split == set(LABELS), f"{name} 类目缺失：{set(LABELS) - labels_in_split}")
    seed_ids = {seed["id"] for seed in ACCEPTANCE_SEEDS}
    _check(seed_ids <= ids["test"], "验收种子未全部在 test")
    _check(not (seed_ids & ids["train"]) and not (seed_ids & ids["val"]), "验收种子泄漏")

    _check(Path(TRAIN_AUGMENTED).exists(), f"缺少 {TRAIN_AUGMENTED}")
    augmented = read_jsonl(TRAIN_AUGMENTED)
    train_ids = {str(r["id"]) for r in splits["train"]}
    for row in augmented:
        _check(str(row["id"]).startswith("aug-"), f"增强 id 非法：{row['id']}")
        _check(str(row["augmented_from"]) in train_ids, f"增强来源不在 train：{row.get('augmented_from')}")
    aug_keys = {normalize_key(str(r["text"])) for r in augmented}
    _check(not (aug_keys & texts["val"]), "增强变体与 val 碰撞")
    _check(not (aug_keys & texts["test"]), "增强变体与 test 碰撞")
    _check(not (aug_keys & texts["train"]), "增强变体与 train 原文碰撞")

    _check(Path(SPOTCHECK_REPORT).exists(), f"缺少 {SPOTCHECK_REPORT}")
    spotcheck = read_json(SPOTCHECK_REPORT)
    _check(spotcheck.get("sampled") == 40, f"抽审样本应为 40：{spotcheck.get('sampled')}")
    rate = float(spotcheck.get("agreement_rate", -1))
    _check(0.0 <= rate <= 1.0, f"一致率越界：{rate}")

    print(
        f"data OK：labeled {len(labeled)} 条（{dict(origins)}），"
        f"桶 single/multi/boundary = {single}/{multi_bucket}/{boundary}，"
        f"多标签 {multi_count} 条，17 类全覆盖；"
        f"splits train/val/test = {len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}，"
        f"增强 {len(augmented)} 条、无泄漏；"
        f"抽审 {spotcheck.get('sampled')} 条、一致率 {rate:.2%}"
    )


def _case_metrics() -> None:
    _check(RESULTS_JSON.exists(), f"缺少 {RESULTS_JSON}（先跑 scripts.evaluate_topic_classifier）")
    payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    expected_keys = {
        "macro_f1",
        "micro_f1",
        "weighted_f1",
        "subset_accuracy",
        "hamming_loss",
        "multilabel_subset_accuracy",
    }
    _check(expected_keys <= set(summary), f"summary 缺字段：{expected_keys - set(summary)}")
    per_class = payload.get("per_class") or []
    _check(len(per_class) == 17, f"per_class 应 17 行：{len(per_class)}")
    required_row = {"label", "precision", "recall", "f1", "support", "tp", "fp", "fn", "tn"}
    for row in per_class:
        _check(required_row <= set(row), f"per_class 行缺字段：{row}")
    confusions = payload.get("confusions") or payload.get("confusion_matrices") or {}
    _check(set(confusions) == set(LABELS), f"混淆矩阵应 17 项：{len(confusions)}")
    _check(isinstance(payload.get("cross_confusions"), list), "cross_confusions 应为 list")

    reports = sorted(REPORTS_DIR.glob("*-ch10-topic-classifier.md"))
    _check(reports, "eval/reports 下缺少 *-ch10-topic-classifier.md")
    report_text = reports[-1].read_text(encoding="utf-8")
    _check(all(label in report_text for label in LABELS), "报告缺少类目名")
    _check("错例复核" in report_text, "报告缺少错例复核段")

    _check(Path(SPOTCHECK_REPORT).exists(), "缺少抽审报告")
    _check(Path(ERROR_REVIEW_REPORT).exists(), "缺少错例复核报告")
    error_report = read_json(ERROR_REVIEW_REPORT)
    total_errors = int(error_report.get("total_errors", 0))
    reviewed = int(error_report.get("reviewed", 0))
    _check(reviewed == total_errors, f"错例复核未覆盖全部：{reviewed}/{total_errors}")
    if total_errors > 0:
        _check(reviewed > 0, "有错例但 reviewed=0")

    print(
        f"metrics OK：macro-F1 {summary['macro_f1']:.4f}，micro-F1 {summary['micro_f1']:.4f}，"
        f"整句全对 {summary['subset_accuracy']:.4f}，hamming {summary['hamming_loss']:.4f}；"
        f"错例复核 {reviewed}/{total_errors}；报告 {reports[-1].name}"
    )
    weakest = sorted(per_class, key=lambda row: (row["f1"], row["label"]))[:3]
    print("最弱 3 类：" + "，".join(f"{r['label']} F1={r['f1']:.3f}" for r in weakest))


async def _case_multi_label() -> None:
    url = settings.topics_service_url.rstrip("/") + "/classify"
    texts = [seed["text"] for seed in ACCEPTANCE_SEEDS]
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json={"texts": texts})
    except httpx.HTTPError as exc:
        raise EvalFailure(f"推理服务不可达（{url}）：{exc}") from exc
    _check(resp.status_code == 200, f"/classify 返回 {resp.status_code}: {resp.text[:200]}")
    results = resp.json().get("results") or []
    _check(len(results) == len(texts), f"返回条数不符：{len(results)}")

    full_hits = 0
    multi_label_hits = 0
    acc01_ok = False
    for seed, result in zip(ACCEPTANCE_SEEDS, results):
        pred = list(result.get("labels") or [])
        probs = result.get("probabilities") or {}
        gold = list(seed["labels"])
        hit = set(gold) & set(pred)
        is_full = set(gold) <= set(pred)
        if is_full:
            full_hits += 1
        if len(hit) >= 2:
            multi_label_hits += 1
        print(
            f"  {seed['id']} {seed['text']} | gold={gold} pred={pred} | "
            + " ".join(f"{g}={float(probs.get(g, 0.0)):.3f}" for g in gold)
            + ("  [全中]" if is_full else "  [未全中]")
        )
        _check(bool(pred), f"{seed['id']} 预测为空")
        _check("其他" not in pred, f"{seed['id']} 预测出现「其他」")
        _check(bool(hit), f"{seed['id']} 未命中任何金标")
        if seed["id"] == "acc-01":
            acc01_ok = {"退换货", "尺码"} <= set(pred) and "其他" not in pred

    _check(acc01_ok, "「买大了想退」必须同时命中 退换货 + 尺码")
    _check(full_hits >= 4, f"金标全命中种子数不足 4/6：{full_hits}")
    _check(multi_label_hits >= 4, f"命中 ≥2 个金标的种子数不足 4/6：{multi_label_hits}")
    print(
        f"multi-label OK：金标全中 {full_hits}/6，命中 ≥2 个金标 {multi_label_hits}/6；"
        f"「买大了想退」= {results[0]['labels']}"
    )


async def _case_batch() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.classify_topics", "--all"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tail = "\n".join(proc.stdout.strip().splitlines()[-6:])
    print("classify_topics --all 输出尾部：")
    print(tail)
    if proc.returncode != 0:
        raise EvalFailure(
            f"classify_topics --all 退出码 {proc.returncode}：{proc.stderr[-300:]}"
        )

    base = "http://localhost:8000"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            dist_resp = await client.get(f"{base}/api/topics/distribution")
            page_resp = await client.get(f"{base}/admin/topics")
    except httpx.HTTPError as exc:
        raise EvalFailure(f"主应用不可达（{base}）：{exc}") from exc
    _check(
        dist_resp.status_code == 200,
        f"/api/topics/distribution 返回 {dist_resp.status_code}",
    )
    data = dist_resp.json()
    items = data.get("items") or []
    _check(len(items) == 17, f"分布 items 应 17 项：{len(items)}")
    _check([i["label"] for i in items] == list(LABELS), "分布 items 顺序应为权威类目顺序")
    _check(data.get("unclassified") == 0, f"仍有未归类：{data.get('unclassified')}")
    total_classified = int(data.get("total_classified", 0))
    _check(total_classified >= 1, "total_classified 应 ≥ 1")
    _check(
        sum(int(i["count"]) for i in items) >= total_classified,
        "各类目计数之和应 ≥ 已归类问题数（多标签）",
    )
    _check(page_resp.status_code == 200 and "主题分布" in page_resp.text, "/admin/topics 页面异常")

    async with async_session_factory() as session:
        low_count = int(
            await session.scalar(select(func.count()).select_from(LowConfidenceQuestion))
            or 0
        )
        topic_count = int(
            await session.scalar(select(func.count()).select_from(TopicClassification))
            or 0
        )
        orphan_count = int(
            await session.scalar(
                select(func.count())
                .select_from(TopicClassification)
                .outerjoin(
                    LowConfidenceQuestion,
                    TopicClassification.question_id == LowConfidenceQuestion.id,
                )
                .where(LowConfidenceQuestion.id.is_(None))
            )
            or 0
        )
    await engine.dispose()
    _check(low_count == topic_count, f"问题池 {low_count} ≠ 归类行 {topic_count}")
    _check(topic_count >= 1, "归类行数应 ≥ 1")
    _check(orphan_count == 0, f"存在孤儿归类行：{orphan_count}")

    print(f"batch OK：{low_count} 条问题全部归类，无孤儿行；主题分布（降序）：")
    for item in sorted(items, key=lambda i: (-int(i["count"]), LABELS.index(i["label"]))):
        bar = "█" * max(0, int(int(item["count"]) * 30 / max(1, max(int(i["count"]) for i in items))))
        print(f"  {item['label']:<6} {int(item['count']):>3}  {bar}")


async def _run(case: str) -> int:
    cases = {
        "data": _case_data,
        "metrics": _case_metrics,
        "multi-label": _case_multi_label,
        "batch": _case_batch,
    }
    failed = False
    order = list(cases) if case == "all" else [case]
    for name in order:
        func = cases[name]
        try:
            if asyncio.iscoroutinefunction(func):
                await func()
            else:
                func()
        except Exception as exc:  # noqa: BLE001 - 验收失败如实打印
            failed = True
            print(f"[FAIL] {name}: {exc}")
            if case != "all":
                break
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> None:
    _reconfigure_stdout()
    parser = argparse.ArgumentParser(description="ch10 多标签主题分类器验收")
    parser.add_argument(
        "--case",
        required=True,
        choices=["data", "metrics", "multi-label", "batch", "all"],
    )
    args = parser.parse_args(argv)
    raise SystemExit(asyncio.run(_run(args.case)))


if __name__ == "__main__":
    main()
