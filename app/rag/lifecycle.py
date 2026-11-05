"""RAG 客户端的进程生命周期：启动预热、退出关闭。

预热失败只 warning，绝不让进程起不来——Ollama 没起或模型没下载时，
聊天、订单、工单都还能用，只有知识库检索这一路变慢或报错；为了一个
可选依赖把整个客服打挂，是把小故障放大成大故障。

关闭顺序固定为 Milvus → 嵌入 → 重排：重排模型占着显存，最后放；
单个关闭失败只 warning，继续关下一个，否则前面的连接会一直挂到
进程被回收。
"""

import asyncio
import inspect
import logging

from app.config import settings
from app.rag.embedding import close_embedder, get_embedder
from app.rag.reranker import close_reranker, get_reranker
from app.rag.vector_store import close_vector_store

logger = logging.getLogger(__name__)


async def warmup_rag() -> None:
    """把嵌入与重排模型的加载耗时从首个用户请求里挪走。"""
    if settings.embed_warmup:
        try:
            await asyncio.wait_for(
                get_embedder().warmup(),
                timeout=settings.embed_warmup_timeout_seconds,
            )
            logger.info("嵌入预热完成")
        except Exception as exc:
            logger.warning("嵌入预热失败（不影响启动）：%s", exc)

    if not settings.rerank_warmup:
        return

    try:
        # get_reranker 是同步阻塞加载（读权重进显存），不能直接在事件循环里跑。
        await asyncio.wait_for(
            asyncio.to_thread(get_reranker),
            timeout=settings.rerank_warmup_timeout_seconds,
        )
        logger.info("重排预热完成")
    except Exception as exc:
        logger.warning("重排预热失败（不影响启动）：%s", exc)


async def close_rag_clients() -> None:
    """按固定顺序关闭三个客户端；单个失败不影响后续。"""
    closers = (
        ("Milvus", close_vector_store),
        ("嵌入", close_embedder),
        ("重排", close_reranker),
    )
    for name, closer in closers:
        try:
            result = closer()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            logger.warning("关闭 %s 失败：%s", name, exc)
