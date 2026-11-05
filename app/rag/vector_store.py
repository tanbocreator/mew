"""Milvus 向量库适配器 v2：dense + BM25 原文 + 元数据，正文仍以 MySQL 为权威。

集合 v2 的六个字段：`id` / `dense` / `text` / `category` / `content_type` /
`sparse`。`sparse` 由 Milvus 的 BM25 Function 在服务端从 `text` 自动生成，
客户端只写前五个；`text` 必须与嵌入用的是同一份 `vector_text`，保证
dense 与 BM25 看的是同一段文字。

错误分成三类，调用方据此决定行为：
- `RagConfigError`：配置/集合结构不对（旧集合、维度不符），要人跑 `--reset`；
- `RagNotReadyError`：集合不存在，先构建知识库；
- `MilvusUnavailableError`：连不上或调用失败，属于可以重试的故障。
"""

import inspect
import logging
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from pymilvus import (
    AnnSearchRequest,
    AsyncMilvusClient,
    DataType,
    Function,
    FunctionType,
    RRFRanker,
)
from pymilvus.milvus_client import IndexParams

from app.config import settings

logger = logging.getLogger(__name__)

TEXT_MAX_BYTES = 65535
REQUIRED_FIELDS = frozenset(
    {"id", "dense", "text", "category", "content_type", "sparse"}
)


class VectorStoreError(Exception):
    """向量库层的基类。"""


class MilvusUnavailableError(VectorStoreError):
    """Milvus 调用失败（连接、超时、服务端错误）。"""


class RagNotReadyError(VectorStoreError):
    """集合还不存在——知识库没构建，或构建只做了一半。"""


class RagConfigError(VectorStoreError):
    """集合结构与配置不一致，必须重建集合。"""


@dataclass(frozen=True)
class VectorHit:
    id: int
    score: float


@dataclass(frozen=True)
class VectorDocument:
    """写入 Milvus 的一条完整文档。

    `text` 与 `vector` 必须来自同一份 `vector_text`；`content_type`
    为空时写成空串（Milvus 的 VARCHAR 字段不可为 NULL）。
    """

    id: int
    vector: Sequence[float]
    text: str
    category: str
    content_type: str | None = None


@runtime_checkable
class VectorStore(Protocol):
    async def ensure_collection(self) -> None: ...

    async def upsert(self, items: Sequence[VectorDocument]) -> None: ...

    async def search(
        self, vector: Sequence[float], *, limit: int, expr: str | None = None
    ) -> list[VectorHit]: ...

    async def bm25_search(
        self, query_text: str, *, limit: int, expr: str | None = None
    ) -> list[VectorHit]: ...

    async def hybrid_search(
        self,
        vector: Sequence[float],
        query_text: str,
        *,
        limit: int,
        rrf_k: int,
        expr: str | None = None,
    ) -> list[VectorHit]: ...

    async def delete(self, ids: Sequence[int]) -> None: ...

    async def drop(self) -> None: ...

    async def close(self) -> None: ...


class MilvusVectorStore:
    """`AsyncMilvusClient` 的薄适配器（schema v2，手搓 schema + 索引）。"""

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
            await self._check_schema()
            return

        schema = self._client.create_schema(
            auto_id=False, enable_dynamic_field=False
        )
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=self._dim)
        schema.add_field(
            "text",
            DataType.VARCHAR,
            max_length=TEXT_MAX_BYTES,
            enable_analyzer=True,
            analyzer_params={"type": "chinese"},
        )
        schema.add_field("category", DataType.VARCHAR, max_length=1024)
        schema.add_field("content_type", DataType.VARCHAR, max_length=128)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(
            Function(
                name="text_bm25",
                function_type=FunctionType.BM25,
                input_field_names=["text"],
                output_field_names=["sparse"],
            )
        )

        indexes = IndexParams()
        indexes.add_index("dense", index_type="AUTOINDEX", metric_type="COSINE")
        indexes.add_index(
            "sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25"
        )

        await self._call(
            "创建集合",
            self._client.create_collection(
                collection_name=self._collection_name,
                schema=schema,
                index_params=indexes,
                # 客户端构造时的一致性不会自动带到每个请求（见 search），
                # 建集合时也显式给一次，保证集合属性与检索口径一致。
                consistency_level=self._consistency_level,
            ),
        )

    async def upsert(self, items: Sequence[VectorDocument]) -> None:
        if not items:
            return

        data = []
        for item in items:
            byte_length = len(item.text.encode("utf-8"))
            if byte_length > TEXT_MAX_BYTES:
                raise ValueError(
                    f"chunk {item.id} 的 text 有 {byte_length} 字节，"
                    f"超过 Milvus VARCHAR({TEXT_MAX_BYTES}) 上限；"
                    "请先拆小该 chunk，不要静默截断"
                )
            data.append(
                {
                    "id": int(item.id),
                    "dense": list(item.vector),
                    "text": item.text,
                    "category": item.category,
                    "content_type": item.content_type or "",
                }
            )

        await self._call(
            "写入向量", self._client.upsert(self._collection_name, data)
        )

    async def search(
        self, vector: Sequence[float], *, limit: int, expr: str | None = None
    ) -> list[VectorHit]:
        await self._require_collection()

        result = await self._call(
            "检索向量",
            self._client.search(
                collection_name=self._collection_name,
                data=[list(vector)],
                anns_field="dense",
                search_params={"metric_type": "COSINE"},
                limit=limit,
                # pymilvus 的参数名是 filter，不是 expr；调用方只拼表达式。
                filter=expr or "",
                # 必须显式带：pymilvus 3.x 的 fast client 不会把构造参数里的
                # consistency_level 带进 search。实测刚 upsert 完立刻搜会偶发
                # 空结果，带上 Strong 后稳定可见。
                consistency_level=self._consistency_level,
            ),
        )
        return _to_hits(result)

    async def bm25_search(
        self, query_text: str, *, limit: int, expr: str | None = None
    ) -> list[VectorHit]:
        await self._require_collection()

        result = await self._call(
            "BM25 检索",
            self._client.search(
                collection_name=self._collection_name,
                data=[query_text],
                anns_field="sparse",
                search_params={"metric_type": "BM25"},
                limit=limit,
                filter=expr or "",
                consistency_level=self._consistency_level,
            ),
        )
        return _to_hits(result)

    async def hybrid_search(
        self,
        vector: Sequence[float],
        query_text: str,
        *,
        limit: int,
        rrf_k: int,
        expr: str | None = None,
    ) -> list[VectorHit]:
        await self._require_collection()

        reqs = [
            AnnSearchRequest(
                data=[list(vector)],
                anns_field="dense",
                param={"metric_type": "COSINE"},
                limit=limit,
                expr=expr,
            ),
            AnnSearchRequest(
                data=[query_text],
                anns_field="sparse",
                param={"metric_type": "BM25"},
                limit=limit,
                expr=expr,
            ),
        ]
        result = await self._call(
            "混合检索",
            self._client.hybrid_search(
                collection_name=self._collection_name,
                reqs=reqs,
                ranker=RRFRanker(k=rrf_k),
                limit=limit,
                output_fields=["id"],
                consistency_level=self._consistency_level,
            ),
        )
        return _to_hits(result)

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
        await self._check_schema()

    async def _check_schema(self) -> None:
        description = await self._call(
            "读取集合 schema",
            self._client.describe_collection(self._collection_name),
        )
        fields = description.get("fields", []) or []
        by_name = {field.get("name"): field for field in fields}

        missing = REQUIRED_FIELDS - by_name.keys()
        if missing:
            raise RagConfigError(
                f"集合 {self._collection_name} 缺少字段 {sorted(missing)}；"
                "这是 ch03 的旧集合，请运行 "
                "uv run python -m scripts.build_knowledge --reset 重建"
            )

        try:
            actual = int((by_name["dense"].get("params") or {}).get("dim"))
        except (TypeError, ValueError):
            actual = -1

        if actual != self._dim:
            raise RagConfigError(
                f"集合 {self._collection_name} 的向量维度 {actual} 与配置 "
                f"EMBED_DIM={self._dim} 不一致；确认后运行 "
                "uv run python -m scripts.build_knowledge --reset"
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


def _to_hits(result) -> list[VectorHit]:
    rows = result[0] if result else []
    hits = [
        VectorHit(id=int(row["id"]), score=float(row["distance"]))
        for row in rows
    ]
    # 三种检索的 score 都是越大越好；显式排序不依赖服务端返回顺序。
    return sorted(hits, key=lambda hit: hit.score, reverse=True)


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
