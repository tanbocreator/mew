"""ch10 训练 CLI：RoBERTa-wwm-ext 全参微调（GPU，早停 + 验证 macro-F1 选最优）。

先跑完数据流水线（collect → generate → clean → label → spotcheck →
apply_topic_review → split → augment），再：
    uv run python -m scripts.train_topic_classifier --download-base
"""

import argparse
import sys
import time
from pathlib import Path

from topic_ml.io import read_jsonl
from topic_ml.paths import BASE_MODEL_DIR, MODEL_DIR, TRAIN, TRAIN_AUGMENTED, VAL
from topic_ml.train import replicate_multilabel, run_training


def _reconfigure_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    _reconfigure_stdout()
    parser = argparse.ArgumentParser(description="ch10 主题分类器全参微调")
    parser.add_argument("--base-dir", default=str(BASE_MODEL_DIR))
    parser.add_argument("--output-dir", default=str(MODEL_DIR))
    parser.add_argument("--download-base", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--multi-replicate",
        type=int,
        default=2,
        help="多标签训练样本重复倍数（2=每条多标签样本额外复制 1 份，默认 2）",
    )
    parser.add_argument(
        "--fp16", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args(argv)

    for path in (Path(TRAIN), Path(TRAIN_AUGMENTED), Path(VAL)):
        if not path.exists():
            print(f"缺少 {path}，请先跑数据流水线（split / augment）")
            raise SystemExit(1)
    base_train = read_jsonl(TRAIN) + read_jsonl(TRAIN_AUGMENTED)
    train_records = replicate_multilabel(base_train, args.multi_replicate)
    val_records = read_jsonl(VAL)
    print(
        f"train={len(train_records)}（原 {len(read_jsonl(TRAIN))} + 增强 "
        f"{len(read_jsonl(TRAIN_AUGMENTED))}，多标签 {args.multi_replicate}x 过采样后 "
        f"{len(train_records)}） val={len(val_records)}"
    )

    started = time.time()
    result = run_training(
        train_records,
        val_records,
        base_dir=Path(args.base_dir),
        output_dir=Path(args.output_dir),
        download_base=args.download_base,
        epochs=args.epochs,
        lr=args.lr,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        max_length=args.max_length,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        patience=args.patience,
        seed=args.seed,
        fp16=args.fp16,
        multi_replicate=args.multi_replicate,
    )
    elapsed = time.time() - started
    print(f"训练完成，用时 {elapsed:.1f}s")
    for item in result["history"]:
        print(
            f"  epoch {item['epoch']}: train_loss={item['train_loss']} "
            f"val_loss={item['val_loss']:.4f} "
            f"val_macro_f1={item['val_macro_f1']:.4f} "
            f"val_micro_f1={item['val_micro_f1']:.4f}"
        )
    print(
        f"best val_macro_f1={result['best_metric']:.4f} → {result['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
