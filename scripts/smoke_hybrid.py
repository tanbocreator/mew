"""Milvus 原生混合检索能力闸（ch04 第一道真实闸）。

这里刻意**不依赖** `app.rag.vector_store` 的适配器：适配器马上要按
schema v2 重写，先用裸 `AsyncMilvusClient` 证明服务端真的支持
BM25 Function、中文 analyzer 与 `hybrid_search`。三者任一不成立，
整章的检索方案就得停下来问，不能先写业务代码再发现。

用法（必须在仓库根目录）：
    uv run python -m scripts.smoke_hybrid

脚本自建临时集合，finally 里删除；不碰正式 knowledge 集合。
"""

import asyncio
import sys
import traceback
import uuid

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

COLLECTION_PREFIX = "knowledge_smoke_"
RRF_K = 60


def _unit(index: int) -> list[float]:
    vector = [0.0] * settings.embed_dim
    vector[index] = 1.0
    return vector


def _ids(results: list[list[dict]]) -> list[int]:
    if not results:
        return []
    ids: list[int] = []
    for row in results[0]:
        entity = row.get("entity") or row
        value = row.get("id", entity.get("id"))
        if value is not None:
            ids.append(int(value))
    return ids


async def _search(client: AsyncMilvusClient, name: str, **kwargs):
    return await client.search(
        collection_name=name,
        output_fields=["text"],
        consistency_level="Strong",
        **kwargs,
    )


async def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    name = f"{COLLECTION_PREFIX}{uuid.uuid4().hex[:8]}"
    client = AsyncMilvusClient(
        uri=settings.milvus_uri,
        token=settings.milvus_token,
        consistency_level="Strong",
    )
    print(f"Milvus: {settings.milvus_uri}")
    print(f"临时集合: {name}")

    try:
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=settings.embed_dim)
        schema.add_field(
            "text",
            DataType.VARCHAR,
            max_length=65535,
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
        await client.create_collection(
            collection_name=name,
            schema=schema,
            index_params=indexes,
            consistency_level="Strong",
        )

        await client.upsert(
            collection_name=name,
            data=[
                {
                    "id": 1,
                    "dense": _unit(0),
                    "text": "F30 智能手机 5000mAh 电池 67W 快充",
                    "category": "型号与参数",
                    "content_type": "faq",
                },
                {
                    "id": 2,
                    "dense": _unit(1),
                    "text": "K20 加湿器 水箱容量 4L",
                    "category": "型号与参数",
                    "content_type": "faq",
                },
                {
                    "id": 3,
                    "dense": _unit(2),
                    "text": "订单实付满 99 元免运费",
                    "category": "配送与运费",
                    "content_type": "policy",
                },
            ],
        )

        dense_ids = _ids(
            await _search(
                client,
                name,
                data=[_unit(0)],
                anns_field="dense",
                search_params={"metric_type": "COSINE"},
                limit=1,
            )
        )
        print(f"[1] dense top-1: {dense_ids}")
        assert dense_ids[:1] == [1], f"dense top-1 不是 F30 行：{dense_ids}"

        bm25_ids = _ids(
            await _search(
                client,
                name,
                data=["F30 电池"],
                anns_field="sparse",
                search_params={"metric_type": "BM25"},
                limit=3,
            )
        )
        print(f"[2] BM25 'F30 电池' top-3: {bm25_ids}")
        assert 1 in bm25_ids, f"BM25 没召回 F30 行：{bm25_ids}"

        fused_ids = _ids(
            await client.hybrid_search(
                collection_name=name,
                reqs=[
                    AnnSearchRequest(
                        [_unit(0)], "dense", {"metric_type": "COSINE"}, limit=3
                    ),
                    AnnSearchRequest(
                        ["F30 电池"], "sparse", {"metric_type": "BM25"}, limit=3
                    ),
                ],
                ranker=RRFRanker(k=RRF_K),
                limit=3,
                output_fields=["text"],
                consistency_level="Strong",
            )
        )
        print(f"[3] hybrid RRF top-3: {fused_ids}")
        assert 1 in fused_ids, f"hybrid 没召回 F30 行：{fused_ids}"

        print("OK: BM25 + 中文 analyzer + hybrid_search 都可用")
        return 0
    except Exception:
        print("FAIL: 混合检索能力闸未通过", file=sys.stderr)
        traceback.print_exc()
        return 1
    finally:
        try:
            await client.drop_collection(collection_name=name)
        except Exception as exc:  # noqa: BLE001 - 清理失败不掩盖主错误
            print(f"清理临时集合失败：{exc}", file=sys.stderr)
        try:
            await client.close()
        except Exception as exc:  # noqa: BLE001
            print(f"关闭 Milvus 客户端失败：{exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
