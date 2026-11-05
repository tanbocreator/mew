"""本地重排冒烟：加载模型、验证分数方向与延迟（spec §8.2）。

验四件事：
1. `RERANK_MODEL_PATH` 配了、模型能加载到指定设备；
2. 所有分数落在 sigmoid 后的 [0, 1]；
3. 正例对（退款时效）分数高于负例对（天气）；
4. 预热后单批 3 条 < 5s——超了说明跑在 CPU 或没进显存，要当面看见。

用法（必须在仓库根目录）：
    uv run python -m scripts.smoke_reranker
"""

import asyncio
import sys
import time

from app.config import settings
from app.rag.reranker import CrossEncoderReranker

QUERY = "退款多久到账"
PASSAGES = [
    "审核通过后 1-3 个工作日原路退回。",
    "今天天气不错。",
    "订单实付满 99 元免运费。",
]


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    if not settings.rerank_model_path:
        print(
            "RERANK_MODEL_PATH 为空。先运行：\n"
            "  uv run python -m scripts.setup_reranker\n"
            "然后把脚本打印的路径写进本地 .env。"
        )
        return 1

    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - 冒烟脚本要给可操作信息
        print(f"import torch 失败：{exc}；先 uv sync")
        return 1

    print(f"模型路径：{settings.rerank_model_path}")
    if torch.cuda.is_available():
        print(
            f"设备：{torch.cuda.get_device_name(0)}，"
            f"已分配显存 {torch.cuda.memory_allocated() / 1024**2:.0f} MiB"
        )
    else:
        print("设备：CPU（CUDA 不可用；生产要求 GPU，见 spec §8.2）")

    started = time.perf_counter()
    reranker = CrossEncoderReranker(
        settings.rerank_model_path,
        device=settings.rerank_device,
        max_length=settings.rerank_max_length,
        batch_size=settings.rerank_batch_size,
    )
    print(f"加载耗时：{time.perf_counter() - started:.2f}s")

    # 第一次推理会触发 CUDA kernel 编译/显存分配，先跑一条不计时。
    await reranker.score("预热", ["预热文本"])
    if torch.cuda.is_available():
        print(f"预热后显存 {torch.cuda.memory_allocated() / 1024**2:.0f} MiB")

    started = time.perf_counter()
    scores = await reranker.score(QUERY, PASSAGES)
    elapsed = time.perf_counter() - started

    print(f"\n查询：{QUERY}")
    for passage, score in zip(PASSAGES, scores):
        print(f"  {score:.4f}  {passage}")
    print(f"单批 {len(PASSAGES)} 条延迟：{elapsed:.2f}s")

    ok = True
    if not all(0.0 <= score <= 1.0 for score in scores):
        print("  FAIL 分数越界：sigmoid 后的分数必须在 [0, 1]")
        ok = False
    if not scores[0] > scores[1]:
        print(f"  FAIL 正例分数 {scores[0]:.4f} 不高于负例 {scores[1]:.4f}")
        ok = False
    if elapsed >= 5:
        print("  FAIL 单批延迟 ≥ 5s：检查 RERANK_DEVICE 是否 cuda、模型是否进显存")
        ok = False

    print(">>> 结论：重排模型可用" if ok else ">>> 结论：重排冒烟失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
