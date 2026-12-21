"""ch10 评测错例清单与 Markdown 报告渲染。"""

import pytest

from app.topics.taxonomy import LABELS
from topic_ml.evaluate import (
    build_error_rows,
    render_error_review_md,
    render_report_md,
)
from topic_ml.metrics import (
    confusion_matrices,
    cross_confusions,
    per_class_report,
    summary_scores,
)
from topic_ml.review import apply_error_review_corrections


def _probs(**overrides):
    row = {name: 0.05 for name in LABELS}
    row.update(overrides)
    return row


def test_build_error_rows_filters_sorts_and_limits():
    gold = [["退换货"], ["退换货", "尺码"], ["其他"], ["物流"]]
    pred = [["退换货"], ["退换货"], ["物流", "运费"], ["运费"]]
    probs = [
        _probs(退换货=0.9),
        _probs(退换货=0.9, 尺码=0.4),
        _probs(物流=0.6, 运费=0.5, 其他=0.2),
        _probs(运费=0.4, 物流=0.3),
    ]
    texts = ["q1", "q2", "q3", "q4"]
    ids = ["a", "b", "c", "d"]
    rows = build_error_rows(gold, pred, probs, texts, ids, top_n=10)
    assert [r["id"] for r in rows] == ["c", "d", "b"]
    assert rows[0]["error_count"] == 3
    assert rows[0]["avg_pred_prob"] == pytest.approx(0.55)
    assert rows[0]["probs"] == {"其他": 0.2, "物流": 0.6, "运费": 0.5}
    assert rows[1]["error_count"] == 2
    assert rows[1]["avg_pred_prob"] == pytest.approx(0.4)
    assert rows[2]["error_count"] == 1
    assert rows[2]["avg_pred_prob"] == pytest.approx(0.9)
    assert rows[2]["gold"] == ["退换货", "尺码"]
    assert rows[2]["pred"] == ["退换货"]

    limited = build_error_rows(gold, pred, probs, texts, ids, top_n=2)
    assert [r["id"] for r in limited] == ["c", "d"]


def _payload():
    gold = [["退换货"], ["退换货", "尺码"], ["其他"], ["运费"]]
    pred = [["退换货"], ["退换货"], ["其他"], ["物流", "运费"]]
    return {
        "generated_at": "2026-12-21T00:00:00+00:00",
        "threshold": 0.2,
        "data": {
            "total_test": 4,
            "origins": {"synthetic": 2, "acceptance": 1, "real": 1},
            "multi_label_test": 2,
        },
        "training_history": [
            {
                "epoch": 1,
                "train_loss": 0.4,
                "val_loss": 0.3,
                "val_macro_f1": 0.5,
                "val_micro_f1": 0.55,
            }
        ],
        "summary": summary_scores(gold, pred),
        "per_class": per_class_report(gold, pred),
        "confusions": confusion_matrices(gold, pred),
        "cross_confusions": cross_confusions(gold, pred, top_n=10),
        "spotcheck": {"sampled": 40, "corrected": 0, "agreement_rate": 1.0},
        "error_count": 2,
    }


def test_render_error_review_md():
    gold = [["退换货", "尺码"], ["其他"]]
    pred = [["退换货"], ["物流", "运费"]]
    rows = build_error_rows(
        gold, pred, [_probs(退换货=0.9, 尺码=0.4), _probs(物流=0.6, 运费=0.5)], ["q1", "q2"], ["e1", "e2"]
    )
    md = render_error_review_md(rows)
    assert "error_review_corrections.json" in md
    assert "e1" in md and "q1" in md and "退换货" in md and "尺码" in md
    assert "e2" in md and "物流" in md


def test_render_report_md_pending_and_reviewed():
    payload = _payload()
    pending = render_report_md(payload, error_review_report=None)
    assert "待人工复核" in pending
    assert "## 每类混淆矩阵" in pending
    assert "## 错例复核结论" in pending
    assert all(label in pending for label in LABELS)
    assert pending.count("### ") == 17

    report = {
        "total_errors": 2,
        "reviewed": 2,
        "model_wrong": 1,
        "label_wrong": 1,
        "items": [
            {"id": "e1", "verdict": "model_wrong", "corrected_labels": None},
            {
                "id": "e2",
                "verdict": "label_wrong",
                "corrected_labels": ["退换货", "尺码"],
            },
        ],
    }
    reviewed = render_report_md(payload, error_review_report=report)
    assert "待人工复核" not in reviewed
    assert "model_wrong" in reviewed and "label_wrong" in reviewed
    assert "e2" in reviewed and "退换货" in reviewed


def test_build_error_rows_then_error_review_corrections():
    gold = [["退换货", "尺码"]]
    pred = [["退换货"]]
    rows = build_error_rows(gold, pred, [_probs(退换货=0.9, 尺码=0.4)], ["q1"], ["e1"])
    report = apply_error_review_corrections(
        {"e1": {"verdict": "label_wrong", "corrected_labels": ["退换货"]}}, rows
    )
    assert report["total_errors"] == 1
    assert report["reviewed"] == 1
    assert report["label_wrong"] == 1
    with pytest.raises(ValueError):
        apply_error_review_corrections({"missing": {"verdict": "model_wrong"}}, rows)
