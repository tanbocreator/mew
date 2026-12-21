"""ch10 导出 ONNX 模型 + labels.json + PyTorch/ONNX Runtime logits 一致性校验。"""

import json
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.topics.taxonomy import LABELS, predict_labels
from topic_ml.metrics import summary_scores

PARITY_TOLERANCE = 1e-3
DEFAULT_THRESHOLD_GRID: tuple[float, ...] = tuple(
    round(0.15 + 0.05 * index, 2) for index in range(10)
)


def build_labels_metadata(
    val_metrics: dict,
    *,
    threshold: float = 0.5,
    max_length: int = 128,
    base_model: str = "hfl/chinese-roberta-wwm-ext",
    created_at: str | None = None,
) -> dict[str, Any]:
    return {
        "labels": list(LABELS),
        "threshold": float(threshold),
        "max_length": int(max_length),
        "base_model": base_model,
        "created_at": created_at
        or datetime.now(timezone.utc).isoformat(),
        "val_metrics": dict(val_metrics or {}),
    }


def validate_labels_metadata(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise ValueError("labels.json 必须是 JSON 对象")
    labels = data.get("labels")
    if not isinstance(labels, list) or len(labels) != len(LABELS):
        raise ValueError(f"labels 必须是 {len(LABELS)} 个类目的列表")
    if list(labels) != list(LABELS):
        raise ValueError("labels 顺序/内容与 app.topics.taxonomy.LABELS 不一致")
    if "threshold" not in data or "max_length" not in data:
        raise ValueError("labels.json 缺少 threshold 或 max_length")


class _LogitsWrapper(torch.nn.Module):
    """把 HF 模型包成只返回 logits、按位置参数传入（方便指定 input_names）。"""

    def __init__(self, model, input_names: Sequence[str]) -> None:
        super().__init__()
        self.model = model
        self.input_names = list(input_names)

    def forward(self, *args):
        kwargs = dict(zip(self.input_names, args))
        return self.model(**kwargs).logits


def calibrate_threshold(
    probabilities: Sequence[dict[str, float]],
    gold_labels: Sequence[Sequence[str]],
    *,
    grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
) -> tuple[float, dict[float, float]]:
    """只在验证集概率上按 macro-F1 网格选全局阈值；返回 (最优阈值, 各阈值分数)。"""
    if not probabilities or len(probabilities) != len(gold_labels):
        raise ValueError("概率与金标条数不一致")
    scores: dict[float, float] = {}
    for threshold in grid:
        threshold = float(threshold)
        predictions = [
            predict_labels(probs, threshold) for probs in probabilities
        ]
        scores[threshold] = float(
            summary_scores(gold_labels, predictions)["macro_f1"]
        )
    best = max(scores, key=lambda key: (scores[key], key))
    return best, scores


def _torch_probabilities(
    torch_model,
    tokenizer,
    texts: Sequence[str],
    *,
    max_length: int = 128,
) -> list[dict[str, float]]:
    torch_model.eval()
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    torch_inputs = {
        name: torch.tensor(values, dtype=torch.long)
        for name, values in encoded.items()
    }
    with torch.no_grad():
        logits = torch_model(**torch_inputs).logits.numpy()
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    return [
        {name: float(row[index]) for index, name in enumerate(LABELS)}
        for row in probs
    ]


def verify_parity(
    torch_model,
    tokenizer,
    onnx_path: Path,
    texts: Sequence[str],
    *,
    max_length: int = 128,
) -> dict[str, Any]:
    torch_model.eval()
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    torch_inputs = {
        name: torch.tensor(values, dtype=torch.long)
        for name, values in encoded.items()
    }
    with torch.no_grad():
        torch_logits = torch_model(**torch_inputs).logits.numpy()

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_names = [item.name for item in session.get_inputs()]
    feed = {}
    for name in input_names:
        if name in encoded:
            feed[name] = np.asarray(encoded[name], dtype=np.int64)
        elif name == "token_type_ids":
            feed[name] = np.zeros_like(np.asarray(encoded["input_ids"], dtype=np.int64))
        else:
            raise RuntimeError(f"ONNX 模型需要未知输入：{name}")
    started = time.perf_counter()
    onnx_logits = session.run(None, feed)[0]
    elapsed_ms = (time.perf_counter() - started) * 1000
    max_abs_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    if max_abs_diff >= PARITY_TOLERANCE:
        raise RuntimeError(
            f"ONNX 与 PyTorch logits 最大绝对误差 {max_abs_diff:.6f} >= {PARITY_TOLERANCE}"
        )
    return {
        "max_abs_diff": max_abs_diff,
        "cpu_ms_per_item": round(elapsed_ms / max(1, len(texts)), 3),
        "verified_samples": len(texts),
    }


def export_to_onnx(
    checkpoint_dir: Path,
    tokenizer_dir: Path,
    output_dir: Path,
    *,
    val_records: Sequence[dict[str, Any]] | None = None,
    threshold: float = 0.5,
    max_length: int = 128,
    opset: int = 17,
    val_metrics: dict | None = None,
    calibrate: bool = True,
) -> dict[str, Any]:
    checkpoint_dir = Path(checkpoint_dir)
    tokenizer_dir = Path(tokenizer_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir))
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    wrapped = _LogitsWrapper(model, [])
    wrapped.eval()

    chosen_threshold = float(threshold)
    grid_scores: dict[float, float] | None = None
    if val_records is not None and calibrate:
        val_texts = [str(record.get("text", "")) for record in val_records]
        val_gold = [list(record.get("labels") or []) for record in val_records]
        val_probs = _torch_probabilities(
            model, tokenizer, val_texts, max_length=max_length
        )
        chosen_threshold, grid_scores = calibrate_threshold(val_probs, val_gold)

    sample = tokenizer(
        ["导出用样例"], padding=True, truncation=True, max_length=max_length
    )
    input_names = list(sample.keys())
    wrapped.input_names = input_names
    args = tuple(torch.tensor(sample[name], dtype=torch.long) for name in input_names)
    dynamic_axes: dict[str, dict[int, str]] = {
        name: {0: "batch", 1: "seq"} for name in input_names
    }
    dynamic_axes["logits"] = {0: "batch"}
    onnx_path = output_dir / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            args=args,
            f=str(onnx_path),
            input_names=input_names,
            output_names=["logits"],
            opset_version=opset,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            dynamo=False,
        )

    tokenizer.save_pretrained(str(output_dir / "tokenizer"))
    metadata = build_labels_metadata(
        val_metrics or {},
        threshold=chosen_threshold,
        max_length=max_length,
    )
    validate_labels_metadata(metadata)
    (output_dir / "labels.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report: dict[str, Any] = {
        "max_abs_diff": None,
        "onnx_size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2),
        "cpu_ms_per_item": None,
        "verified_samples": 0,
        "threshold": chosen_threshold,
        "threshold_grid_macro_f1": grid_scores,
    }
    if val_records:
        texts = [str(record.get("text", "")) for record in val_records[:10]]
        parity = verify_parity(
            model,
            tokenizer,
            onnx_path,
            texts,
            max_length=max_length,
        )
        report.update(parity)
        report["onnx_size_mb"] = round(onnx_path.stat().st_size / 1024 / 1024, 2)
    (output_dir / "export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
