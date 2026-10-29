"""RAG 客户端的进程生命周期：启动预热、退出关闭。

预热失败只 warning，绝不让进程起不来——Ollama 没起时聊天、订单、工单
都还能用，只有知识库检索这一路变慢；为了一个可选依赖把整个客服打挂，
是把小故障放大成大故障。同理，关闭时 Milvus 关失败也必须继续关嵌入，
否则嵌入的 HTTP 连接会一直挂到进程被回收。
"""

import asyncio
import logging

from app.config import settings
from app.rag.embedding import close_embedder, get_embedder
from app.rag.vector_store import close_vector_store

logger = logging.getLogger(__name__)


async def warmup_rag() -> None:
    """提前发一次嵌入请求，把模型加载的几秒从首个用户请求里挪走。"""
    if not settings.embed_warmup:
        return

    try:
        await asyncio.wait_for(
            get_embedder().warmup(),
            timeout=settings.embed_warmup_timeout_seconds,
        )
        logger.info("嵌入预热完成")
    except Exception as exc:
        logger.warning("嵌入预热失败（不影响启动）：%s", exc)


async def close_rag_clients() -> None:
    """关闭 Milvus 客户端与嵌入客户端，两者互相独立。"""
    for name, closer in (("Milvus", close_vector_store), ("嵌入", close_embedder)):
        try:
            await closer()
        except Exception as exc:
            logger.warning("关闭 %s 失败：%s", name, exc)
