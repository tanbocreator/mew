"""内置工具的登记清单（ch08 spec §5.2）。

顺序即模型看到的顺序。`create_ticket` 排最后——它是有副作用的工具，
排前面会让模型更容易顺手建单。`query_faq` 的 RAG 长超时/零重试也在这里
声明，不再散落在执行外壳的 if 分支里。
"""

from app.config import settings
from app.tools.faq import query_faq
from app.tools.logistics import query_logistics
from app.tools.order import query_order
from app.tools.product import query_product
from app.tools.registry import register_tool
from app.tools.ticket import create_ticket


def register_builtins() -> None:
    """登记五个内置工具；重复调用会因重名抛 `ToolRegistryError`。"""
    register_tool(query_order)
    register_tool(query_logistics)
    register_tool(
        query_faq,
        timeout_seconds=settings.rag_tool_timeout_seconds,
        max_retries=0,
    )
    register_tool(query_product)
    register_tool(create_ticket, permission="write")
