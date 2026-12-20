"""ch10 ONNX 主题分类器：加载导出产物并做 CPU 批推理。

产物目录（`settings.topic_model_dir`）约定：
- `model.onnx`：输入 tokenizer 字段（input_ids / attention_mask / 可选 token_type_ids），输出 logits；
- `tokenizer/`：`save_pretrained` 保存的分词器；
- `labels.json`：17 类顺序、阈值、max_length（必须与 `app.topics.taxonomy.LABELS` 一致）。
"""

import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from app.topics import taxonomy


class TopicModelError(RuntimeError):
    """模型目录/标签文件缺失或非法：启动即报错，不静默降级。"""


@dataclass(frozen=True)
class ClassifierOutput:
    labels: list[str]
    probabilities: dict[str, float]


def load_labels_metadata(
    model_dir: str | Path,
) -> tuple[tuple[str, ...], float, int]:
    """读 labels.json 并校验类目顺序与权威表一致。"""
    path = Path(model_dir) / "labels.json"
    if not path.is_file():
        raise TopicModelError(f"缺少模型标签文件：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TopicModelError(f"labels.json 无法解析：{path}（{exc}）") from exc
    if not isinstance(data, dict):
        raise TopicModelError(f"labels.json 必须是 JSON 对象：{path}")
    try:
        labels = tuple(data["labels"])
        threshold = float(data["threshold"])
        max_length = int(data["max_length"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TopicModelError(
            f"labels.json 缺字段或类型不对（需要 labels/threshold/max_length）：{path}"
        ) from exc
    if labels != taxonomy.LABELS:
        raise TopicModelError(
            f"labels.json 的类目表与 app.topics.taxonomy 不一致：{path}"
        )
    if not 0.0 <= threshold <= 1.0:
        raise TopicModelError(f"labels.json 的 threshold 越界：{threshold}")
    if max_length <= 0:
        raise TopicModelError(f"labels.json 的 max_length 非法：{max_length}")
    return labels, threshold, max_length


class OnnxTopicClassifier:
    """ONNX Runtime CPU 批推理；同步接口，内部加锁保证 tokenizer/会话线程安全。"""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.labels, self.threshold, self.max_length = load_labels_metadata(
            self.model_dir
        )
        onnx_path = self.model_dir / "model.onnx"
        tokenizer_dir = self.model_dir / "tokenizer"
        if not onnx_path.is_file():
            raise TopicModelError(f"缺少 ONNX 模型文件：{onnx_path}")
        if not tokenizer_dir.is_dir():
            raise TopicModelError(f"缺少 tokenizer 目录：{tokenizer_dir}")
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_dir), local_files_only=True
            )
            self._session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # noqa: BLE001 - 统一包成配置错误
            raise TopicModelError(f"加载主题分类模型失败：{exc}") from exc
        self._input_names = [item.name for item in self._session.get_inputs()]
        self._lock = threading.Lock()

    def predict(self, texts: Sequence[str]) -> list[ClassifierOutput]:
        if not texts:
            return []
        with self._lock:
            encoded = self._tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
            feed: dict[str, Any] = {}
            for name in self._input_names:
                if name in encoded:
                    feed[name] = np.asarray(encoded[name], dtype=np.int64)
                elif name == "token_type_ids":
                    feed[name] = np.zeros_like(input_ids)
                else:
                    raise TopicModelError(f"ONNX 模型需要未知输入：{name}")
            logits = self._session.run(None, feed)[0]
        probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
        outputs: list[ClassifierOutput] = []
        for row in probs:
            prob_map = {
                name: float(row[index]) for index, name in enumerate(self.labels)
            }
            outputs.append(
                ClassifierOutput(
                    labels=taxonomy.predict_labels(prob_map, self.threshold),
                    probabilities=prob_map,
                )
            )
        return outputs
