"""ch10 评测错例清单与 Markdown 报告渲染。"""

from collections.abc import Mapping, Sequence
from typing import Any

from app.topics.taxonomy import LABEL_INDEX, LABELS
from topic_ml.review import render_error_review_section


def build_error_rows(
    gold_labels: Sequence[Sequence[str]],
    pred_labels: Sequence[Sequence[str]],
    prob_rows: Sequence[Mapping[str, float]],
    texts: Sequence[str],
    ids: Sequence[str],
    *,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """整句标签集合不全对的样本（按错误数降序、同数按 avg_pred_prob 升序）取前 top_n。"""
    lengths = {
        len(gold_labels),
        len(pred_labels),
        len(prob_rows),
        len(texts),
        len(ids),
    }
    if len(lengths) != 1:
        raise ValueError("gold/pred/probs/texts/ids 长度不一致")
    rows: list[dict[str, Any]] = []
    for gold, pred, probs, text, item_id in zip(
        gold_labels, pred_labels, prob_rows, texts, ids
    ):
        gold_set = set(gold)
        pred_set = set(pred)
        if gold_set == pred_set:
            continue
        involved = sorted(gold_set | pred_set, key=LABEL_INDEX.__getitem__)
        avg_pred_prob = (
            sum(float(probs.get(label, 0.0)) for label in pred) / len(pred)
            if pred
            else 0.0
        )
        rows.append(
            {
                "id": str(item_id),
                "text": str(text),
                "gold": list(gold),
                "pred": list(pred),
                "error_count": len(gold_set ^ pred_set),
                "avg_pred_prob": round(avg_pred_prob, 4),
                "probs": {
                    label: round(float(probs.get(label, 0.0)), 4)
                    for label in involved
                },
            }
        )
    rows.sort(key=lambda row: (-row["error_count"], row["avg_pred_prob"], row["id"]))
    return rows[:top_n]


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_error_review_md(rows: Sequence[dict[str, Any]]) -> str:
    lines = [
        "# ch10 错例人工复核清单",
        "",
        f"共 {len(rows)} 条整句判错（按错误数降序、同数按平均预测概率升序）。",
        "逐条判 `model_wrong`（模型错）或 `label_wrong`（金标有误，需附正确标签）；",
        "把结论写到 `data/topic/eval/error_review_corrections.json`，格式：",
        '`{"<id>": {"verdict": "model_wrong"}}` 或 '
        '`{"<id>": {"verdict": "label_wrong", "corrected_labels": ["标签1", ...]}}`',
        "",
        "| id | 问题 | 金标 | 预测 | 相关概率 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        probs_text = "、".join(
            f"{label}={value:.2f}" for label, value in row["probs"].items()
        )
        lines.append(
            "| {id} | {text} | {gold} | {pred} | {probs} |".format(
                id=_md(row["id"]),
                text=_md(row["text"]),
                gold=_md("、".join(row["gold"])),
                pred=_md("、".join(row["pred"])),
                probs=_md(probs_text),
            )
        )
    lines.extend(
        [
            "",
            "应用复核：`uv run python -m scripts.apply_topic_review --errors`",
            "刷新报告：`uv run python -m scripts.evaluate_topic_classifier`",
        ]
    )
    return "\n".join(lines) + "\n"


def render_report_md(
    payload: dict[str, Any],
    *,
    error_review_report: dict[str, Any] | None,
) -> str:
    lines: list[str] = [
        "# ch10 · 多标签主题分类器评测报告",
        "",
        f"生成时间：{payload.get('generated_at', '')}  "
        f"阈值：{payload.get('threshold')}",
        "",
        "## 数据构成",
        "",
    ]
    data = payload.get("data", {})
    for key, value in data.items():
        if isinstance(value, dict):
            rendered = "、".join(f"{k}={v}" for k, v in value.items())
        else:
            rendered = value
        lines.append(f"- {key}：{rendered}")

    lines.extend(["", "## 训练曲线", "", "| epoch | train_loss | val_loss | val_macro_f1 | val_micro_f1 |", "|---|---|---|---|---|"])
    for item in payload.get("training_history", []):
        lines.append(
            f"| {item.get('epoch')} | {item.get('train_loss')} | "
            f"{item.get('val_loss')} | {item.get('val_macro_f1')} | "
            f"{item.get('val_micro_f1')} |"
        )

    lines.extend(["", "## 测试集总览", "", "| 指标 | 值 |", "|---|---|"])
    for key, value in payload.get("summary", {}).items():
        lines.append(f"| {key} | {float(value):.4f} |")

    lines.extend(
        [
            "",
            "## 每类指标",
            "",
            "| 类目 | support | TP | FP | FN | TN | Precision | Recall | F1 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in payload.get("per_class", []):
        lines.append(
            f"| {row['label']} | {row['support']} | {row['tp']} | {row['fp']} | "
            f"{row['fn']} | {row['tn']} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} |"
        )

    lines.extend(["", "## 每类混淆矩阵", ""])
    confusions = payload.get("confusions", {})
    for label in LABELS:
        matrix = confusions.get(label, {})
        lines.extend(
            [
                f"### {label}",
                "",
                "| 金标 \\ 预测 | 有 | 无 |",
                "|---|---|---|",
                f"| 有 | TP={matrix.get('tp')} | FN={matrix.get('fn')} |",
                f"| 无 | FP={matrix.get('fp')} | TN={matrix.get('tn')} |",
                "",
            ]
        )

    lines.extend(["## 跨类混淆 Top-10", "", "| 金标 → 预测 | 次数 |", "|---|---|"])
    cross = payload.get("cross_confusions", [])
    if cross:
        for item in cross:
            lines.append(
                f"| {item['gold_label']} → {item['pred_label']} | {item['count']} |"
            )
    else:
        lines.append("| （无） | 0 |")

    spotcheck = payload.get("spotcheck")
    lines.extend(["", "## 人工抽审一致率", ""])
    if spotcheck:
        rate = float(spotcheck.get("agreement_rate", 0.0))
        lines.append(
            f"抽样 {spotcheck.get('sampled')} 条，纠偏 {spotcheck.get('corrected')} 条，"
            f"一致率 {rate:.2%}。"
        )
    else:
        lines.append("暂无抽审报告（先跑 scripts.apply_topic_review）。")

    lines.extend(
        [
            "",
            "## 错例复核结论",
            "",
            render_error_review_section(error_review_report),
            "",
            "## 验收结论",
            "",
            payload.get("conclusion", "自动指标与混淆矩阵已产出；多标签联动验收见 eval.run_ch10_eval --case multi-label。"),
            "",
        ]
    )
    return "\n".join(lines)
