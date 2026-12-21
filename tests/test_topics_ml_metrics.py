"""ch10 多标签评测指标纯函数。"""

import pytest

from app.topics.taxonomy import LABELS
from topic_ml.metrics import (
    confusion_matrices,
    cross_confusions,
    per_class_report,
    summary_scores,
)
from topic_ml.train import TopicDataset, compute_metrics_from_probs

GOLD = [["退换货"], ["退换货", "尺码"], ["其他"]]
PRED = [["退换货"], ["退换货"], ["其他"]]


def test_summary_scores_hand_computed():
    scores = summary_scores(GOLD, PRED)
    assert set(scores) == {
        "macro_f1",
        "micro_f1",
        "weighted_f1",
        "subset_accuracy",
        "hamming_loss",
        "multilabel_subset_accuracy",
    }
    assert scores["macro_f1"] == pytest.approx(2 / 17)
    assert scores["micro_f1"] == pytest.approx(2 * 1.0 * 0.75 / 1.75)
    assert scores["weighted_f1"] == pytest.approx(0.75)
    assert scores["subset_accuracy"] == pytest.approx(2 / 3)
    assert scores["hamming_loss"] == pytest.approx(1 / 51)
    assert scores["multilabel_subset_accuracy"] == pytest.approx(0.0)


def test_per_class_report_rows_and_counts():
    rows = per_class_report(GOLD, PRED)
    assert [row["label"] for row in rows] == list(LABELS)
    assert len(rows) == 17
    by = {row["label"]: row for row in rows}
    assert by["退换货"] == {
        "label": "退换货",
        "support": 2,
        "tp": 2,
        "fp": 0,
        "fn": 0,
        "tn": 1,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert by["尺码"]["support"] == 1
    assert by["尺码"]["tp"] == 0 and by["尺码"]["fp"] == 0 and by["尺码"]["fn"] == 1
    assert by["尺码"]["precision"] == 0.0
    assert by["尺码"]["recall"] == 0.0
    assert by["尺码"]["f1"] == 0.0
    assert by["评价"]["support"] == 0
    assert by["评价"]["tn"] == 3
    assert by["评价"]["precision"] == 0.0
    assert by["评价"]["f1"] == 0.0


def test_confusion_matrices_each_sums_to_n():
    matrices = confusion_matrices(GOLD, PRED)
    assert set(matrices) == set(LABELS)
    for label, mat in matrices.items():
        assert set(mat) == {"tp", "fp", "fn", "tn"}
        assert sum(mat.values()) == len(GOLD), label
    assert matrices["退换货"] == {"tp": 2, "fp": 0, "fn": 0, "tn": 1}
    assert matrices["尺码"] == {"tp": 0, "fp": 0, "fn": 1, "tn": 2}


def test_cross_confusions_sorted_and_truncated():
    gold = [
        ["退换货"],
        ["退换货"],
        ["尺码"],
        ["运费"],
        ["运费"],
        ["发票"],
    ]
    pred = [
        ["物流"],
        ["物流"],
        ["退换货"],
        ["物流"],
        ["物流"],
        ["发票"],
    ]
    pairs = cross_confusions(gold, pred, top_n=2)
    assert len(pairs) == 2
    assert pairs[0] == {"gold_label": "退换货", "pred_label": "物流", "count": 2}
    all_pairs = cross_confusions(gold, pred, top_n=10)
    # 运费→物流 2 条同数，按 LABELS 顺序（退换货 0 在 运费 5 前）
    assert all_pairs[0]["count"] == 2
    assert all_pairs[1] == {"gold_label": "运费", "pred_label": "物流", "count": 2}
    assert all(p["gold_label"] != p["pred_label"] for p in all_pairs)
    assert all(set(p) == {"gold_label", "pred_label", "count"} for p in all_pairs)


def _probs(**overrides):
    row = {name: 0.1 for name in LABELS}
    row.update(overrides)
    return [row[name] for name in LABELS]


def test_compute_metrics_from_probs_matches_labels():
    probs = [
        _probs(退换货=0.9),
        _probs(退换货=0.8, 尺码=0.7),
        _probs(其他=0.9),
        _probs(运费=0.9, 物流=0.8, 其他=0.6),
    ]
    gold = [["退换货"], ["退换货", "尺码"], ["其他"], ["运费"]]
    expected = summary_scores(
        gold,
        [["退换货"], ["退换货", "尺码"], ["其他"], ["物流", "运费"]],
    )
    result = compute_metrics_from_probs(probs, gold)
    assert set(result) == {"f1_macro", "f1_micro"}
    assert result["f1_macro"] == pytest.approx(expected["macro_f1"])
    assert result["f1_micro"] == pytest.approx(expected["micro_f1"])


class _FakeTokenizer:
    def __call__(self, texts, padding=True, truncation=True, max_length=128):
        encoded = {
            "input_ids": [[1, 2, 3] for _ in texts],
            "attention_mask": [[1, 1, 1] for _ in texts],
        }
        return encoded


def test_topic_dataset_encodes_multihot_and_tokenizer_fields():
    records = [
        {"id": "a", "text": "买大了想退", "labels": ["退换货", "尺码"]},
        {"id": "b", "text": "你好", "labels": ["其他"]},
    ]
    dataset = TopicDataset(records, _FakeTokenizer(), max_length=128)
    assert len(dataset) == 2
    item = dataset[0]
    assert item["input_ids"] == [1, 2, 3]
    assert item["attention_mask"] == [1, 1, 1]
    assert item["labels"] == [1.0, 0.0, 1.0] + [0.0] * 13 + [0.0]
    assert dataset[1]["labels"][-1] == 1.0


def test_replicate_multilabel_only_duplicates_multi():
    from topic_ml.train import replicate_multilabel

    records = [
        {"id": "a", "text": "买大了想退", "labels": ["退换货", "尺码"]},
        {"id": "b", "text": "你好", "labels": ["其他"]},
    ]
    snapshot = [dict(r) for r in records]
    out = replicate_multilabel(records, 2)
    assert [r["id"] for r in out] == ["a", "b", "dup1-a"]
    assert records == snapshot
    assert replicate_multilabel(records, 1) == records
