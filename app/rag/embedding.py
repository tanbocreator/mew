"""嵌入客户端：说 OpenAI 协议，实际指向本地 Ollama 的 BGE-M3。

为什么自己写而不直接用 LangChain 的 embeddings：这里只需要
`POST /v1/embeddings` 一件事，而构建流程与在线检索共用同一个客户端；
用一层薄适配器能精确控制分批、超时、排序、归一化与错误边界。

`max_retries=0`：重试语义由工具层（`run_tool`）统一管，SDK 再偷偷
重试一次会让「一次超时」变成三倍等待，还会让超时预算失真。
"""

import logging
import math
from typing import Protocol, Sequence, runtime_checkable

from openai import AsyncOpenAI

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """嵌入调用或结果校验失败。调用方据此把它当故障（ok=False）。"""


class EmbeddingDimensionError(EmbeddingError):
    """返回维度与配置/集合的维度不一致。

    单独一个类型：维度错通常意味着换了模型或集合建错，重试没有意义，
    错误信息要能把「期望多少、实际多少」直接说出来。
    """


@runtime_checkable
class EmbeddingClient(Protocol):
    """构建流程与检索层只依赖这四个方法，测试用假实现替换。"""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def warmup(self) -> None: ...

    async def close(self) -> None: ...


class OpenAICompatibleEmbedder:
    """OpenAI 兼容嵌入客户端。

    `dim` 会写进 Milvus 集合 schema，因此每条结果都先与它比对：
    宁可在构建时当场炸，也不要把错维度的向量写进集合。
    所有向量在这里统一做 L2 归一化，索引用 COSINE 时相似度范围才稳定。
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dim: int,
        batch_size: int = 16,
        timeout: float = 30.0,
        client: object | None = None,
    ) -> None:
        self._model = model
        self._dim = dim
        self._batch_size = max(1, batch_size)
        self._timeout = timeout
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            # 空输入不发请求：某些上游对空 input 会直接 400。
            return []

        items = list(texts)
        vectors: list[list[float]] = []
        for offset in range(0, len(items), self._batch_size):
            batch = items[offset : offset + self._batch_size]
            vectors.extend(await self._embed_batch(batch, offset))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    async def warmup(self) -> None:
        """用一条短文本把模型加载进显存；结果本身不重要。"""
        await self.embed_query("预热")

    async def close(self) -> None:
        await self._client.close()

    async def _embed_batch(
        self, batch: list[str], offset: int
    ) -> list[list[float]]:
        try:
            response = await self._client.embeddings.create(
                model=self._model,
                input=batch,
                encoding_format="float",
                timeout=self._timeout,
            )
        except Exception as exc:  # noqa: BLE001 - 统一翻译成领域错误
            raise EmbeddingError(
                f"嵌入请求失败（model={self._model}, 批次偏移={offset}）：{exc}"
            ) from exc

        # 上游不保证返回顺序，按 index 排回输入顺序。
        data = sorted(response.data, key=lambda item: item.index)
        if len(data) != len(batch):
            raise EmbeddingError(
                f"嵌入返回条数 {len(data)} 与输入条数 {len(batch)} 不一致"
                f"（model={self._model}, 批次偏移={offset}）"
            )

        vectors: list[list[float]] = []
        for item in data:
            vector = [float(value) for value in item.embedding]
            if len(vector) != self._dim:
                raise EmbeddingDimensionError(
                    f"嵌入维度 {len(vector)} 与配置 EMBED_DIM={self._dim} 不一致"
                    f"（model={self._model}）"
                )
            vectors.append(_normalize(vector))
        return vectors


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        raise EmbeddingError("嵌入返回了零向量，无法归一化")
    return [value / norm for value in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """余弦相似度；任一向量为零向量时返回 0.0（没有方向可比）。"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


_embedder: EmbeddingClient | None = None


def get_embedder() -> EmbeddingClient:
    """进程级懒加载单例：构建脚本与在线检索共用同一只客户端。"""
    global _embedder
    if _embedder is None:
        _embedder = OpenAICompatibleEmbedder(
            base_url=settings.embed_base_url,
            api_key=settings.embed_api_key,
            model=settings.embed_model,
            dim=settings.embed_dim,
            batch_size=settings.embed_batch_size,
            timeout=settings.embed_timeout_seconds,
        )
    return _embedder


async def close_embedder() -> None:
    """有则关、关完置空；重复调用安全。"""
    global _embedder
    if _embedder is None:
        return
    await _embedder.close()
    _embedder = None
