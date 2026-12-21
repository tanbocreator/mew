"""ch10 测试集评测：ONNX 产物推理 + 17 类指标/混淆矩阵报告 + 错例复核清单。

不覆盖已存在的 `data/topic/eval/error_review_corrections.json`（只在其不存在时建空模板），
重复运行用于在人工复核后刷新报告里的「错例复核结论」。
"""

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.topics.classifier import OnnxTopicClassifier
from app.topics.text_clean import clean_rules
from app.topics.taxonomy import LABELS
from topic_ml.evaluate import (
    build_error_rows,
    render_error_review_md,
    render_report_md,
)
from topic_ml.io import read_json, read_jsonl, write_json
from topic_ml.metrics import (
    confusion_matrices,
    cross_confusions,
    per_class_report,
    summary_scores,
)
from topic_ml.paths import (
    ERROR_REVIEW_CORRECTIONS,
    ERROR_REVIEW_JSON,
    ERROR_REVIEW_MD,
    ERROR_REVIEW_REPORT,
    MODEL_DIR,
    SPOTCHECK_REPORT,
    SPLIT_SUMMARY,
    TEST,
    TRAIN,
    TRAIN_AUGMENTED,
    VAL,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "eval" / "results"
REPORTS_DIR = ROOT / "eval" / "reports"


def _reconfigure_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    _reconfigure_stdout()
    if not Path(TEST).exists():
        print(f"缺少 {TEST}，请先跑 split")
        raise SystemExit(1)
    test_records = read_jsonl(TEST)
    classifier = OnnxTopicClassifier(settings.topic_model_dir)
    texts = [str(record["text"]) for record in test_records]
    cleaned = [clean_rules(text) for text in texts]
    outputs = classifier.predict(cleaned)
    pred = [output.labels for output in outputs]
    gold = [list(record["labels"]) for record in test_records]
    prob_rows = [output.probabilities for output in outputs]
    ids = [str(record["id"]) for record in test_records]

    summary = summary_scores(gold, pred)
    per_class = per_class_report(gold, pred)
    confusions = confusion_matrices(gold, pred)
    cross = cross_confusions(gold, pred, top_n=10)

    error_rows = build_error_rows(
        gold, pred, prob_rows, texts, ids, top_n=20
    )
    total_errors = sum(
        1 for g, p in zip(gold, pred) if set(g) != set(p)
    )
    Path(ERROR_REVIEW_MD).parent.mkdir(parents=True, exist_ok=True)
    Path(ERROR_REVIEW_MD).write_text(
        render_error_review_md(error_rows), encoding="utf-8"
    )
    write_json(ERROR_REVIEW_JSON, {"rows": error_rows, "total": total_errors})
    if not Path(ERROR_REVIEW_CORRECTIONS).exists():
        write_json(ERROR_REVIEW_CORRECTIONS, {})

    training_history = (
        read_json(Path(MODEL_DIR) / "train_history.json")
        if (Path(MODEL_DIR) / "train_history.json").exists()
        else []
    )
    spotcheck = (
        read_json(SPOTCHECK_REPORT)
        if Path(SPOTCHECK_REPORT).exists()
        else None
    )
    error_review_report = (
        read_json(ERROR_REVIEW_REPORT)
        if Path(ERROR_REVIEW_REPORT).exists()
        else None
    )
    split_info = (
        read_json(SPLIT_SUMMARY) if Path(SPLIT_SUMMARY).exists() else {}
    )
    origins = Counter(record.get("origin", "unknown") for record in test_records)
    data = {
        "total_test": len(test_records),
        "origins": dict(origins),
        "multi_label_test": sum(1 for labels in gold if len(labels) >= 2),
        "train_size": len(read_jsonl(TRAIN)) + len(read_jsonl(TRAIN_AUGMENTED))
        if Path(TRAIN).exists() and Path(TRAIN_AUGMENTED).exists()
        else None,
        "val_size": len(read_jsonl(VAL)) if Path(VAL).exists() else None,
        "dataset_total": split_info.get("total"),
    }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "threshold": classifier.threshold,
        "model_dir": str(settings.topic_model_dir),
        "data": data,
        "training_history": training_history,
        "summary": summary,
        "per_class": per_class,
        "confusions": confusions,
        "cross_confusions": cross,
        "spotcheck": spotcheck,
        "error_count": total_errors,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = (
        REPORTS_DIR
        / f"{datetime.now().date().isoformat()}-ch10-topic-classifier.md"
    )
    payload["report_path"] = str(report_path)
    (RESULTS_DIR / "ch10-topic-classifier.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_report_md(payload, error_review_report=error_review_report),
        encoding="utf-8",
    )

    print(
        f"测试集 {len(test_records)} 条 · 阈值 {classifier.threshold} · "
        f"macro-F1 {summary['macro_f1']:.4f} · micro-F1 {summary['micro_f1']:.4f} · "
        f"整句全对 {summary['subset_accuracy']:.4f} · hamming {summary['hamming_loss']:.4f}"
    )
    weakest = sorted(per_class, key=lambda row: (row["f1"], row["label"]))[:3]
    print("最弱 3 类：" + "，".join(f"{r['label']} F1={r['f1']:.3f}" for r in weakest))
    print(
        f"整句错例 {total_errors} 条 → {ERROR_REVIEW_MD}（清单前 {len(error_rows)} 条）"
    )
    print(f"报告 → {report_path}")


if __name__ == "__main__":
    main()
