"""售后服务 MCP Server（ch08 spec §10）。

独立进程，Streamable HTTP。两个工具：查在保（`query_warranty`）、
查退货进度（`query_return_progress`）。返回内部码，翻人话交给客服系统
引擎的 formatter。
"""

import argparse
import os

from mcp.server.fastmcp import FastMCP

from mock_data.return_flow import mock_return_progress
from mock_data.warranty import mock_warranty


def _default_port() -> int:
    return int(os.getenv("MCP_AFTER_SALES_PORT", "9102"))


mcp = FastMCP(
    "售后服务",
    host=os.getenv("MCP_AFTER_SALES_HOST", "127.0.0.1"),
    port=_default_port(),
    streamable_http_path="/mcp",
)


@mcp.tool()
def query_warranty(order_id: str) -> dict:
    """查询订单商品是否还在保修期内。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
    return mock_warranty(order_id)


@mcp.tool()
def query_return_progress(order_id: str) -> dict:
    """查询订单的退货申请进度。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
    return mock_return_progress(order_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="售后服务 MCP Server")
    parser.add_argument("--host", default=mcp.settings.host)
    parser.add_argument("--port", type=int, default=mcp.settings.port)
    args = parser.parse_args()
    mcp.settings.host = args.host
    mcp.settings.port = args.port
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
