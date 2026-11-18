"""Milvus 冒烟：连通性 + COSINE 方向 + 集合维度。

用一个 dim=4 的临时集合验「越大越相似」，不碰正式的 knowledge 集合。
正式集合存在时只读取维度并与 EMBED_DIM 比较，不做任何删除或修改。

运行：`uv run python -m scripts.smoke_milvus`
"""

import asyncio
import sys
import uuid

from app.config import settings
from app.rag.vector_store import MilvusVectorStore, VectorDocument


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    temp_collection = f"smoke_{uuid.uuid4().hex[:8]}"
    print(f"[milvus] uri = {settings.milvus_uri}")
    print(f"[milvus] 临时集合 = {temp_collection} (dim=4)")

    store = MilvusVectorStore(
        uri=settings.milvus_uri,
        token=settings.milvus_token,
        collection=temp_collection,
        dim=4,
        consistency_level=settings.milvus_consistency_level,
    )

    ok = False
    try:
        await store.ensure_collection()
        await store.upsert(
            [
                VectorDocument(
                    id=1,
                    vector=[1.0, 0.0, 0.0, 0.0],
                    text="测试文本一",
                    category="测试",
                    content_type="qa",
                ),
                VectorDocument(
                    id=2,
                    vector=[0.0, 1.0, 0.0, 0.0],
                    text="测试文本二",
                    category="测试",
                    content_type="qa",
                ),
            ]
        )
        hits = await store.search([1.0, 0.0, 0.0, 0.0], limit=2)
        print(f"[search] {hits}")

        assert hits, "检索没有返回结果"
        assert hits[0].id == 1 and abs(hits[0].score - 1.0) < 1e-6, (
            f"top-1 应为 id=1 / score≈1.0，实际 {hits[0]}"
        )
        second = next((hit for hit in hits if hit.id == 2), None)
        assert second is not None and abs(second.score) < 1e-6, (
            f"正交向量 id=2 的 score 应≈0.0，实际 {second}"
        )
        print("[方向] COSINE 越大越相似：id=1≈1.0，id=2≈0.0 ✓")

        # 正式集合只检查、不修改。这里用适配器持有的客户端，避免再开连接。
        exists = await store._client.has_collection(settings.milvus_collection)
        if not exists:
            print(f"[info] 正式集合 {settings.milvus_collection} 尚未创建")
        else:
            description = await store._client.describe_collection(
                settings.milvus_collection
            )
            fields = {
                field.get("name"): field for field in description.get("fields", [])
            }
            missing = {
                "id", "dense", "text", "category", "content_type", "sparse"
            } - fields.keys()
            if missing:
                print(
                    f"[warn] 正式集合缺少字段 {sorted(missing)}："
                    "这是 ch03 旧集合，需要运行 scripts.build_knowledge --reset"
                )
            else:
                actual_dim = int(
                    (fields["dense"].get("params") or {}).get("dim")
                )
                print(
                    f"[info] 正式集合 {settings.milvus_collection} 存在，"
                    f"向量维度 = {actual_dim}，EMBED_DIM = {settings.embed_dim}"
                )
                if actual_dim != settings.embed_dim:
                    print(
                        "[warn] 维度不一致：需要确认后运行 "
                        "scripts.build_knowledge --reset"
                    )

        ok = True
    except Exception as exc:  # noqa: BLE001 - 冒烟脚本要给出可操作信息
        print(f"[失败] {type(exc).__name__}: {exc}")
        print(
            "检查：Milvus 是否在跑、MILVUS_URI 是否对、"
            "集合维度是否与 EMBED_DIM 一致"
        )
    finally:
        try:
            await store.drop()
            print("[清理] 临时集合已删除")
        except Exception as exc:  # noqa: BLE001
            print(f"[清理失败] 删除临时集合 {temp_collection} 失败：{exc}")
            ok = False
        await store.close()

    if ok:
        print(">>> 结论：Milvus 连通 + COSINE 方向正确")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
