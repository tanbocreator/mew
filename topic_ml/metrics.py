"""ch10 多标签评测指标纯函数（训练验证、评测报告共用）。"""

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score, hamming_loss as sklearn_hamming_loss

from app.topics.taxonomy import LABEL_INDEX, LABELS


def _normalize(label_rows: Sequence[Sequence[str]]) -> list[set[str]]:
    return [set(labels) for labels in label_rows]


def _binary_matrix(label_sets: Sequence[set[str]]) -> np.ndarray:
    return np.array(
        [[1 if label in item else 0 for label in LABELS] for item in label_sets],
        dtype=int,
    )


def summary_scores(
    gold_labels: Sequence[Sequence[str]],
    pred_labels: Sequence[Sequence[str]],
) -> dict[str, float]:
    """整体指标：macro/micro/weighted F1、subset accuracy、hamming loss、多标签整句全对率。"""
    gold_sets = _normalize(gold_labels)
    pred_sets = _normalize(pred_labels)
    if len(gold_sets) != len(pred_sets):
        raise ValueError("gold 与 pred 条数不一致")
    total = len(gold_sets)
    keys = (
        "macro_f1",
        "micro_f1",
        "weighted_f1",
        "subset_accuracy",
        "hamming_loss",
        "multilabel_subset_accuracy",
    )
    if total == 0:
        return {key: 0.0 for key in keys}
    gold_bin = _binary_matrix(gold_sets)
    pred_bin = _binary_matrix(pred_sets)
    subset = sum(
        1 for gold, pred in zip(gold_sets, pred_sets) if gold == pred
    ) / total
    multi_indices = [
        index for index, gold in enumerate(gold_sets) if len(gold) >= 2
    ]
    if multi_indices:
        multi_exact = sum(
            1
            for index in multi_indices
            if gold_sets[index] == pred_sets[index]
        ) / len(multi_indices)
    else:
        multi_exact = 0.0
    return {
        "macro_f1": float(
            f1_score(gold_bin, pred_bin, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(gold_bin, pred_bin, average="micro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(gold_bin, pred_bin, average="weighted", zero_division=0)
        ),
        "subset_accuracy": float(subset),
        "hamming_loss": float(sklearn_hamming_loss(gold_bin, pred_bin)),
        "multilabel_subset_accuracy": float(multi_exact),
    }


def per_class_report(
    gold_labels: Sequence[Sequence[str]],
    pred_labels: Sequence[Sequence[str]],
) -> list[dict]:
    """17 类逐类 support/tp/fp/fn/tn/P/R/F1（按 LABELS 顺序，zero_division=0）。"""
    gold_sets = _normalize(gold_labels)
    pred_sets = _normalize(pred_labels)
    if len(gold_sets) != len(pred_sets):
        raise ValueError("gold 与 pred 条数不一致")
    total = len(gold_sets)
    rows: list[dict] = []
    for label in LABELS:
        tp = fp = fn = 0
        for gold, pred in zip(gold_sets, pred_sets):
            in_gold = label in gold
            in_pred = label in pred
            if in_gold and in_pred:
                tp += 1
            elif in_pred:
                fp += 1
            elif in_gold:
                fn += 1
        support = tp + fn
        tn = total - tp - fp - fn
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        rows.append(
            {
                "label": label,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def confusion_matrices(
    gold_labels: Sequence[Sequence[str]],
    pred_labels: Sequence[Sequence[str]],
) -> dict[str, dict[str, int]]:
    """每类 2×2 混淆矩阵（tp/fp/fn/tn；四数之和 = 样本数）。"""
    return {
        row["label"]: {
            "tp": row["tp"],
            "fp": row["fp"],
            "fn": row["fn"],
            "tn": row["tn"],
        }
        for row in per_class_report(gold_labels, pred_labels)
    }


def cross_confusions(
    gold_labels: Sequence[Sequence[str]],
    pred_labels: Sequence[Sequence[str]],
    top_n: int = 10,
) -> list[dict]:
    """跨类误判配对：金标 A 被预测出 B（A≠B）的计数，count 降序、同数按 LABELS 顺序。"""
    gold_sets = _normalize(gold_labels)
    pred_sets = _normalize(pred_labels)
    if len(gold_sets) != len(pred_sets):
        raise ValueError("gold 与 pred 条数不一致")
    counts: dict[tuple[str, str], int] = {}
    for gold, pred in zip(gold_sets, pred_sets):
        for gold_label in gold:
            for pred_label in pred:
                if gold_label != pred_label:
                    key = (gold_label, pred_label)
                    counts[key] = counts.get(key, 0) + 1
    ordered = sorted(
        counts.items(),
        key=lambda item: (
            -item[1],
            LABEL_INDEX.get(item[0][0], 10**6),
            LABEL_INDEX.get(item[0][1], 10**6),
        ),
    )[:top_n]
    return [
        {"gold_label": gold_label, "pred_label": pred_label, "count": count}
        for (gold_label, pred_label), count in ordered
    ]
