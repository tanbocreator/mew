"""ch10 导出 ONNX 推理产物：model.onnx + tokenizer/ + labels.json + export_report.json。

前置：已跑 train_topic_classifier（data/topic/model/best 与 tokenizer/ 存在）、
已跑 split（splits/val.jsonl 用于一致性校验）。
"""

import sys
from pathlib import Path

from topic_ml.export_onnx import export_to_onnx
from topic_ml.io import read_json, read_jsonl
from topic_ml.paths import MODEL_DIR, VAL


def _reconfigure_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8")


def _load_val_metrics(model_dir: Path) -> dict:
    history_path = model_dir / "train_history.json"
    if not history_path.exists():
        return {}
    history = read_json(history_path)
    if not history:
        return {}
    best = max(history, key=lambda item: item.get("val_macro_f1", 0.0))
    return {
        "f1_macro": best.get("val_macro_f1"),
        "f1_micro": best.get("val_micro_f1"),
        "epoch": best.get("epoch"),
    }


def main() -> None:
    _reconfigure_stdout()
    model_dir = Path(MODEL_DIR)
    checkpoint_dir = model_dir / "best"
    tokenizer_dir = model_dir / "tokenizer"
    for path in (checkpoint_dir, tokenizer_dir, Path(VAL)):
        if not path.exists():
            print(f"缺少 {path}，请先跑训练 / split")
            raise SystemExit(1)
    try:
        report = export_to_onnx(
            checkpoint_dir,
            tokenizer_dir,
            model_dir,
            val_records=read_jsonl(VAL),
            val_metrics=_load_val_metrics(model_dir),
        )
    except Exception as exc:  # noqa: BLE001 - CLI 失败退出码 1
        print(f"导出失败：{exc}")
        raise SystemExit(1)
    print(
        f"ONNX 导出完成：max_abs_diff={report['max_abs_diff']:.2e} "
        f"size={report['onnx_size_mb']}MB "
        f"cpu_ms_per_item={report['cpu_ms_per_item']} "
        f"verified_samples={report['verified_samples']} "
        f"threshold={report['threshold']} → {model_dir}"
    )


if __name__ == "__main__":
    main()
