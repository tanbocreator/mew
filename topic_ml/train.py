"""ch10 训练：RoBERTa-wwm-ext 全参微调（multi_label_classification + BCE）。

验证集每 epoch 评 macro-F1，早停 patience=2，load_best_model_at_end 选最优。
"""

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from app.topics.taxonomy import LABELS, predict_labels, to_multihot
from topic_ml.metrics import summary_scores


class TopicDataset(Dataset):
    """把记录 tokenize 成固定字段，labels 为 17 维 multi-hot float。"""

    def __init__(self, records: Sequence[dict[str, Any]], tokenizer, max_length: int = 128):
        self.records = list(records)
        self.encodings = tokenizer(
            [str(record.get("text", "")) for record in self.records],
            padding=False,
            truncation=True,
            max_length=max_length,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {
            key: list(values[index]) for key, values in self.encodings.items()
        }
        item["labels"] = to_multihot(self.records[index].get("labels") or [])
        return item


class _TopicCollator:
    """DataCollatorWithPadding 管输入字段，labels 单独转成 float 张量。"""

    def __init__(self, tokenizer) -> None:
        self._pad = DataCollatorWithPadding(tokenizer)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        labels = [feature.pop("labels") for feature in features]
        batch = self._pad(features)
        batch["labels"] = torch.tensor(labels, dtype=torch.float)
        return batch


def replicate_multilabel(
    records: Sequence[dict[str, Any]], times: int = 2
) -> list[dict[str, Any]]:
    """训练期多标签过采样：多标签样本额外复制 (times-1) 份，不改原记录。"""
    base = [dict(record) for record in records]
    if times <= 1:
        return base
    extra: list[dict[str, Any]] = []
    for copy_index in range(1, times):
        for record in records:
            if len(record.get("labels") or []) >= 2:
                duplicate = dict(record)
                duplicate["id"] = f"dup{copy_index}-{record['id']}"
                extra.append(duplicate)
    return base + extra


def compute_metrics_from_probs(
    prob_matrix: Sequence[Sequence[float]],
    gold_labels: Sequence[Sequence[str]],
    threshold: float = 0.5,
) -> dict[str, float]:
    """概率矩阵（列序 = LABELS）→ predict_labels 后算 macro/micro F1。"""
    if len(prob_matrix) != len(gold_labels):
        raise ValueError("概率矩阵行数与金标条数不一致")
    pred_labels: list[list[str]] = []
    for row in prob_matrix:
        if len(row) != len(LABELS):
            raise ValueError("概率矩阵列数必须为 17")
        probs = {name: float(row[index]) for index, name in enumerate(LABELS)}
        pred_labels.append(predict_labels(probs, threshold))
    scores = summary_scores(gold_labels, pred_labels)
    return {"f1_macro": scores["macro_f1"], "f1_micro": scores["micro_f1"]}


def _compute_metrics(eval_pred) -> dict[str, float]:
    logits = eval_pred.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = np.asarray(logits, dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-logits))
    label_ids = np.asarray(eval_pred.label_ids)
    gold_labels = [
        [
            LABELS[index]
            for index in range(len(LABELS))
            if label_ids[row][index] > 0.5
        ]
        for row in range(label_ids.shape[0])
    ]
    return compute_metrics_from_probs(probs, gold_labels)


def download_base_model(
    target_dir: Path,
    repo_id: str = "hfl/chinese-roberta-wwm-ext",
) -> None:
    """从 hf-mirror 拉基座到本地目录（已存在 config.json 则跳过）。"""
    target = Path(target_dir)
    if (target / "config.json").exists():
        return
    from huggingface_hub import snapshot_download

    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(target), endpoint=endpoint)
    if not (target / "config.json").exists():
        raise RuntimeError(f"基座下载失败：{target} 缺少 config.json")


def _normalize_history(log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    pending_losses: list[float] = []
    for entry in log_history:
        loss = entry.get("loss")
        if loss is not None:
            pending_losses.append(float(loss))
        if "eval_f1_macro" not in entry:
            continue
        epoch = int(round(float(entry.get("epoch", len(history) + 1))))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(sum(pending_losses) / len(pending_losses), 4)
                if pending_losses
                else None,
                "val_loss": float(entry.get("eval_loss", 0.0)),
                "val_macro_f1": float(entry.get("eval_f1_macro", 0.0)),
                "val_micro_f1": float(entry.get("eval_f1_micro", 0.0)),
            }
        )
        pending_losses = []
    return history


def run_training(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    *,
    base_dir: Path,
    output_dir: Path,
    download_base: bool = False,
    epochs: int = 8,
    lr: float = 2e-5,
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
    max_length: int = 128,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    patience: int = 2,
    seed: int = 42,
    fp16: bool = True,
    multi_replicate: int = 1,
) -> dict[str, Any]:
    base_dir = Path(base_dir)
    output_dir = Path(output_dir)
    if download_base:
        download_base_model(base_dir)
    if not (base_dir / "config.json").exists():
        raise RuntimeError(f"缺少基座模型：{base_dir}（加 --download-base）")
    if fp16 and not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA 才能 fp16 训练")
    set_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(base_dir),
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
    )
    trainable = model.num_parameters(only_trainable=True)
    total_params = model.num_parameters()
    print(
        f"model: labels={len(LABELS)} trainable={trainable} total={total_params} "
        f"full_finetune={trainable == total_params}"
    )

    steps_per_epoch = math.ceil(len(train_records) / max(1, train_batch_size))
    total_steps = steps_per_epoch * epochs
    warmup_steps = (
        max(1, round(warmup_ratio * total_steps))
        if warmup_ratio > 0 and total_steps > 0
        else 0
    )
    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        num_train_epochs=epochs,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        fp16=fp16,
        seed=seed,
        report_to="none",
        logging_steps=10,
        lr_scheduler_type="linear",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=TopicDataset(train_records, tokenizer, max_length),
        eval_dataset=TopicDataset(val_records, tokenizer, max_length),
        data_collator=_TopicCollator(tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=patience,
                early_stopping_threshold=0.001,
            )
        ],
    )
    trainer.train()

    history = _normalize_history(list(trainer.state.log_history))
    best_metric = max((item["val_macro_f1"] for item in history), default=0.0)
    best_dir = output_dir / "best"
    model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(output_dir / "tokenizer"))

    output_dir.mkdir(parents=True, exist_ok=True)
    import json

    (output_dir / "train_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    actual_args = {
        "base_dir": str(base_dir),
        "output_dir": str(output_dir),
        "epochs": epochs,
        "lr": lr,
        "train_batch_size": train_batch_size,
        "eval_batch_size": eval_batch_size,
        "max_length": max_length,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "warmup_steps": warmup_steps,
        "patience": patience,
        "seed": seed,
        "fp16": fp16,
        "multi_replicate": multi_replicate,
        "train_size": len(train_records),
        "val_size": len(val_records),
        "trainable_params": trainable,
        "total_params": total_params,
    }
    (output_dir / "training_args.json").write_text(
        json.dumps(actual_args, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "history": history,
        "best_metric": best_metric,
        "best_checkpoint": str(best_dir),
    }
