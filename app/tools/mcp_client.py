"""MCP 客户端装配（ch08 spec §10.3）。

用 `langchain-mcp-adapters` 的 `MultiServerMCPClient` 接两个业务 Server，
Streamable HTTP 传输；按 Server 名取工具，来源可归因（审计 `source`）。

两个关键选项：

- `handle_tool_errors=False`：默认 True 会把 MCP 执行错误包成一条「成功」
  的 ToolMessage，绕过引擎的重试/审计分诊；这里要它照常抛出来。
- `tool_name_prefix=False`：三个 MCP 工具名两两不重名，也不与内置重名；
  不加前缀，模型看到的工具名保持 `query_logistics` 这类短名。

客户端是懒建的进程级单例；不持有长连接（适配器默认一次调用建一次会话），
所以没有需要关闭的连接。单测用 `set_mcp_client_for_tests` 注入假客户端。
"""

import logging
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import settings

logger = logging.getLogger(__name__)

_client: Any | None = None


def server_connections() -> dict[str, dict[str, Any]]:
    """连接配置：Server 名 → 适配器连接字典。"""
    return {
        "logistics": {
            "transport": "streamable_http",
            "url": settings.mcp_logistics_url,
        },
        "after_sales": {
            "transport": "streamable_http",
            "url": settings.mcp_after_sales_url,
        },
    }


def build_mcp_client() -> MultiServerMCPClient:
    return MultiServerMCPClient(
        server_connections(),
        handle_tool_errors=False,
        tool_name_prefix=False,
    )


def get_mcp_client() -> Any:
    global _client
    if _client is None:
        _client = build_mcp_client()
    return _client


def set_mcp_client_for_tests(client: Any | None) -> None:
    """测试注入假客户端；传 None 清掉，下次 get 会重建真客户端。"""
    global _client
    _client = client
