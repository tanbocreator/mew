"""Milvus 向量库适配器：只存 `id + vector`，正文以 MySQL 为权威。

集合的主键就是 `knowledge_chunks.id`，因此删除/重建/续做全部按主键对齐；
检索拿到的 id 回 MySQL 取正文与元数据，Milvus 不承担任何内容存储。

错误分成三类，调用方据此决定行为：
- `RagConfigError`：配置/集合维度不对，重试无意义，要人去跑 `--reset`；
- `RagNotReadyError`：集合不存在，先构建知识库；
- `MilvusUnavailableError`：连不上或调用失败，属于可以重试的故障。
"""

import inspect
import logging
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from pymilvus import AsyncMilvusClient

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """向量库层的基类。"""


class MilvusUnavailableError(VectorStoreError):
    """Milvus 调用失败（连接、超时、服务端错误）。"""


class RagNotReadyError(VectorStoreError):
    """集合还不存在——知识库没构建，或构建只做了一半。"""


class RagConfigError(VectorStoreError):
    """集合维度与配置不一致，必须重建集合。"""


@dataclass(frozen=True)
class VectorHit:
    id: int
    score: float


@runtime_checkable
class VectorStore(Protocol):
    async def ensure_collection(self) -> None: ...

    async def upsert(self, items: Sequence[tuple[int, Sequence[float]]]) -> None: ...

    async def search(
        self, vector: Sequence[float], *, limit: int
    ) -> list[VectorHit]: ...

    async def delete(self, ids: Sequence[int]) -> None: ...

    async def drop(self) -> None: ...

    async def close(self) -> None: ...


class MilvusVectorStore:
    """`AsyncMilvusClient` 的薄适配器。

    只用 fast path（`create_collection` 一次给齐 dimension / metric /
    主键），它自带 AUTOINDEX 与 load；手搓 schema + index + load 三步
    没有收益，反而多出三处版本差异。
    """

    def __init__(
        self,
        *,
        uri: str,
        token: str = "",
        collection: str,
        dim: int,
        consistency_level: str = "Strong",
        client: object | None = None,
    ) -> None:
        self._collection_name = collection
        self._dim = dim
        self._consistency_level = consistency_level
        self._client = client or AsyncMilvusClient(
            uri=uri,
            token=token,
            consistency_level=consistency_level,
        )

    async def ensure_collection(self) -> None:
        exists = await self._call(
            "检查集合是否存在", self._client.has_collection(self._collection_name)
        )
        if exists:
            await self._check_dim()
            return

        await self._call(
            "创建集合",
            self._client.create_collection(
                collection_name=self._collection_name,
                dimension=self._dim,
                primary_field_name="id",
                id_type="int",
                vector_field_name="vector",
                metric_type="COSINE",
                auto_id=False,
                # 客户端构造时的一致性不会自动带到每个请求（见 search），
                # 建集合时也显式给一次，保证集合属性与检索口径一致。
                consistency_level=self._consistency_level,
            ),
        )

    async def upsert(
        self, items: Sequence[tuple[int, Sequence[float]]]
    ) -> None:
        if not items:
            return

        data = [
            {"id": int(chunk_id), "vector": list(vector)}
            for chunk_id, vector in items
        ]
        await self._call(
            "写入向量", self._client.upsert(self._collection_name, data)
        )

    async def search(
        self, vector: Sequence[float], *, limit: int
    ) -> list[VectorHit]:
        await self._require_collection()

        result = await self._call(
            "检索向量",
            self._client.search(
                self._collection_name,
                data=[list(vector)],
                anns_field="vector",
                search_params={"metric_type": "COSINE"},
                limit=limit,
                # 必须显式带：pymilvus 3.x 的 fast client 不会把构造参数里的
                # consistency_level 带进 search。实测 1024 维临时集合里，
                # 刚 upsert 完立刻搜，8 次里有 1-4 次返回空；带上 Strong
                # 后 8/8 都能立刻看到。正式构建与验收之间虽然有间隔，
                # 但这属于「配置写了却没生效」，不能靠时间差掩盖。
                consistency_level=self._consistency_level,
            ),
        )

        rows = result[0] if result else []
        hits = [
            VectorHit(id=int(row["id"]), score=float(row["distance"]))
            for row in rows
        ]
        # COSINE 下 distance 就是相似度，越大越相似；显式排序不依赖
        # 服务端返回顺序，也让假客户端与真库行为一致。
        return sorted(hits, key=lambda hit: hit.score, reverse=True)

    async def delete(self, ids: Sequence[int]) -> None:
        if not ids:
            return
        await self._call(
            "删除向量",
            self._client.delete(self._collection_name, ids=list(ids)),
        )

    async def drop(self) -> None:
        exists = await self._call(
            "检查集合是否存在", self._client.has_collection(self._collection_name)
        )
        if exists:
            await self._call(
                "删除集合", self._client.drop_collection(self._collection_name)
            )

    async def close(self) -> None:
        client = self._client
        self._client = None
        if client is None:
            return

        closer = getattr(client, "close", None)
        if closer is None:
            return

        result = closer()
        if inspect.isawaitable(result):
            await result

    async def _require_collection(self) -> None:
        exists = await self._call(
            "检查集合是否存在", self._client.has_collection(self._collection_name)
        )
        if not exists:
            raise RagNotReadyError(
                f"向量集合 {self._collection_name} 不存在，"
                "请先运行 scripts.build_knowledge"
            )
        await self._check_dim()

    async def _check_dim(self) -> None:
        description = await self._call(
            "读取集合 schema",
            self._client.describe_collection(self._collection_name),
        )
        fields = description.get("fields", [])
        vector_field = next(
            (field for field in fields if field.get("name") == "vector"), None
        )
        if vector_field is None:
            raise RagConfigError(
                f"集合 {self._collection_name} 里找不到 vector 字段，"
                "请运行 scripts.build_knowledge --reset 重建"
            )

        try:
            actual = int((vector_field.get("params") or {}).get("dim"))
        except (TypeError, ValueError):
            actual = -1

        if actual != self._dim:
            raise RagConfigError(
                f"集合 {self._collection_name} 的向量维度 {actual} 与配置 "
                f"EMBED_DIM={self._dim} 不一致；确认后运行 "
                "scripts.build_knowledge --reset"
            )

    async def _call(self, operation: str, awaitable):
        """统一把 Milvus 调用异常翻译成 `MilvusUnavailableError`。

        显式抛出的三类领域错误原样向上——尤其是 `RagConfigError` 和
        `RagNotReadyError`，它们必须让上层看见原始原因，不能被包成
        「连不上」。
        """
        try:
            return await awaitable
        except (VectorStoreError,) as exc:
            raise exc
        except Exception as exc:  # noqa: BLE001 - 统一翻译成领域错误
            raise MilvusUnavailableError(f"{operation}失败：{exc}") from exc


_vector_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    """进程级懒加载单例：检索与构建共用同一只客户端。"""
    global _vector_store
    if _vector_store is None:
        _vector_store = MilvusVectorStore(
            uri=settings.milvus_uri,
            token=settings.milvus_token,
            collection=settings.milvus_collection,
            dim=settings.embed_dim,
            consistency_level=settings.milvus_consistency_level,
        )
    return _vector_store


async def close_vector_store() -> None:
    """有则关、关完置空；重复调用安全。"""
    global _vector_store
    if _vector_store is None:
        return
    await _vector_store.close()
    _vector_store = None
