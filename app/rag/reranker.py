"""本地 CrossEncoder 重排：bge-reranker-v2-m3 进程内推理（spec §8）。

模块顶层**不 import torch / sentence_transformers**：这两个包拖慢所有
单测与启动，而且没装模型的环境应该能正常 import 本模块、在真正调用时
才报 `RagConfigError`。加载放在 `_load_model`（`__init__` 调用）与
`get_reranker` 的异常包装里。

重排分数是 sigmoid 后的 0–1，越大越相关。它是**精排**，不是第二条召回
路径：上游 hybrid 已经给出候选集，这里只负责排序与截断。
"""

import asyncio
import logging
import sys
import threading
from pathlib import Path
from typing import Protocol, Sequence

from app.config import settings
from app.rag.vector_store import RagConfigError

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    async def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def _load_model(model_path: str, *, device: str, max_length: int):
    """延迟导入重依赖；单独成函数是为了单测能 monkeypatch 掉真加载。"""
    import torch
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        model_path,
        num_labels=1,
        max_length=max_length,
        activation_fn=torch.nn.Sigmoid(),
        device=device,
    )


class CrossEncoderReranker:
    """`sentence_transformers.CrossEncoder` 的薄封装。

    `predict` 是同步的 CPU/GPU 计算，`score` 用 `to_thread` 把它挪出事件
    循环；同一实例的推理用 `threading.Lock` 串行化——CrossEncoder 不是
    线程安全的，并发调用会抢显存。
    """

    def __init__(
        self,
        model_path: str,
        *,
        device: str,
        max_length: int,
        batch_size: int,
        model: object | None = None,
    ) -> None:
        self._model = (
            model
            if model is not None
            else _load_model(model_path, device=device, max_length=max_length)
        )
        self._batch_size = batch_size
        self._lock = threading.Lock()

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return await asyncio.to_thread(self._score_sync, query, passages)

    def _score_sync(self, query: str, passages: Sequence[str]) -> list[float]:
        pairs = [(query, passage) for passage in passages]
        with self._lock:
            scores = self._model.predict(pairs, batch_size=self._batch_size)
        return [float(score) for score in scores]


_reranker: Reranker | None = None


def get_reranker() -> Reranker:
    """懒加载单例：第一次真正需要重排时才把模型读进显存。

    未配置路径、目录不存在、加载失败都抛 `RagConfigError`，
    **不静默退化成只做向量检索**——那样检索质量掉一截还看不出来。
    """
    global _reranker
    if _reranker is not None:
        return _reranker

    path = settings.rerank_model_path
    if not path:
        raise RagConfigError(
            "未配置 RERANK_MODEL_PATH，重排不可用；请在 .env 里指向 "
            "bge-reranker-v2-m3 的模型目录"
        )
    if not Path(path).is_dir():
        raise RagConfigError(
            f"RERANK_MODEL_PATH={path} 不是存在的目录；请检查模型是否下载完整"
        )

    try:
        _reranker = CrossEncoderReranker(
            path,
            device=settings.rerank_device,
            max_length=settings.rerank_max_length,
            batch_size=settings.rerank_batch_size,
        )
    except Exception as exc:  # noqa: BLE001 - 一律翻译成可操作的配置错误
        raise RagConfigError(f"加载重排模型失败（{path}）：{exc}") from exc
    return _reranker


def close_reranker() -> None:
    """置空单例并尽量释放显存；重复调用安全。"""
    global _reranker
    if _reranker is None:
        return
    _reranker = None

    # 只有 torch 已经被加载时才清缓存：为了清缓存去 import torch 反而
    # 会把整个 CUDA 栈拖进来，违背模块顶层的延迟加载约定。
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - 释放失败不影响关闭流程
        logger.warning("释放重排模型显存失败：%s", exc)
