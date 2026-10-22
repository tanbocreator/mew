"""嵌入上游冒烟：Ollama bge-m3 通不通、维度是不是 1024、语义是不是靠谱。

整章的方案压在一个外部前提上：嵌入服务真的能返回 BGE-M3 的 1024 维向量。
维度会被写死进 Milvus 集合的 schema，集合建好后改不了——**先验掉，比建完库
灌了一半才发现对不上便宜得多**。所以这一步在写 spec 之前先跑。

验三件事：

1. **连通**：Ollama 的 OpenAI 兼容端点 `/v1/embeddings` 能返回结果；
2. **维度**：每条向量必须是 `settings.embed_dim`（BGE-M3 = 1024）；
3. **语义**：「邮费」和「运费」的余弦相似度应当明显高于「邮费」和「退货」。
   第 3 条不是形式主义：ch03 的验收题就是「邮费是多少」，而知识文档里
   刻意不写「邮费」二字——如果模型给不出有判别力的相似度，整个验收会
   倒在这一步，早点知道比建完库再知道好。

运行（必须在仓库根目录，`-m` 形式）：

    uv run python -m scripts.smoke_embedding

前置：`ollama pull bge-m3`，且 Ollama 在跑。首次调用会加载模型，
耗时可能到十几秒；之后会快很多。
"""

import asyncio
import math
import sys
import time

from openai import AsyncOpenAI

from app.config import settings

TEXTS = ["邮费是多少", "运费怎么算", "退货政策是什么"]


def cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度。冒烟脚本自己算，不引额外依赖。"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


async def main() -> int:
    client = AsyncOpenAI(
        base_url=settings.embed_base_url,
        api_key=settings.embed_api_key,
        timeout=120,
    )
    try:
        started = time.perf_counter()
        response = await client.embeddings.create(
            model=settings.embed_model, input=TEXTS
        )
        elapsed = time.perf_counter() - started

        vectors = [item.embedding for item in response.data]
        dims = {len(vector) for vector in vectors}
        print(
            f"[连通] {len(vectors)} 条向量，维度 {sorted(dims)}，"
            f"耗时 {elapsed:.2f}s（首次含模型加载）"
        )

        if len(vectors) != len(TEXTS):
            print(f"[失败] 期望 {len(TEXTS)} 条向量，实际 {len(vectors)} 条")
            return 1
        if dims != {settings.embed_dim}:
            print(
                f"[失败] 期望维度 {settings.embed_dim}，实际 {sorted(dims)}；"
                f"改 EMBED_DIM 前请先确认模型，别去改 Milvus 的集合"
            )
            return 1

        ship_vs_shipping = cosine(vectors[0], vectors[1])
        ship_vs_return = cosine(vectors[0], vectors[2])
        print(
            f"[语义] 邮费↔运费 {ship_vs_shipping:.4f}；"
            f"邮费↔退货 {ship_vs_return:.4f}"
        )
        # 只要排序对即可，不钉具体数值——模型的相似度绝对值会随版本变化。
        if ship_vs_shipping <= ship_vs_return:
            print(
                "[失败] 「邮费↔运费」没有高于「邮费↔退货」，"
                "语义检索的前提不成立，先别往下做"
            )
            return 1

        print("[通过] 嵌入上游可用，维度 1024，语义排序正确")
        return 0
    except Exception as exc:
        print(f"[失败] {type(exc).__name__}: {exc}")
        print("检查：Ollama 是否在跑、是否已 `ollama pull bge-m3`、EMBED_BASE_URL 是否对")
        return 1
    finally:
        await client.close()


if __name__ == "__main__":
    # Windows 控制台默认 GBK，不重配就打印不了中文/符号。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
