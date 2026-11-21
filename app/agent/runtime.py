"""进程级 Agent runtime：建检查点、建图、暴露 FastAPI 依赖。

`agent_runtime()` 不接收模型，内部才 `get_chat_model()`：测试只要 patch
这个函数就能完全绕开真模型与 `data/checkpoints.sqlite`，不需要在 lifespan
的参数求值阶段先失败一次。
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Request
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from app.agent.deps import default_deps
from app.agent.graph import build_graph
from app.config import settings
from app.llm import get_chat_model


@asynccontextmanager
async def agent_runtime() -> AsyncIterator[CompiledStateGraph]:
    """持有 checkpointer 连接，yield 编译好的图。

    目录/文件不可写直接抛：不静默退回 InMemorySaver——那会让「重启后状态
    没了」变成只有线上偶发的问题。
    """
    path = Path(settings.checkpoint_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    async with AsyncSqliteSaver.from_conn_string(
        str(path)
    ) as checkpointer:
        yield build_graph(default_deps(get_chat_model()), checkpointer)


def get_agent_graph(request: Request) -> CompiledStateGraph:
    """FastAPI 依赖：图由 lifespan 建好挂在 `app.state`。"""
    return request.app.state.agent_graph
