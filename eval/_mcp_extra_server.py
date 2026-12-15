"""mcp-refresh 评估用的临时 MCP Server（端口 9199）。

默认只暴露 `query_delivery_eta`；环境变量 `EXTRA_TOOL=1` 时额外注册
`query_delivery_eta_v2`，模拟「在 Server 侧新加一个工具、只重启该 Server」。
"""

import argparse
import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    "刷新测试",
    host="127.0.0.1",
    port=9199,
    streamable_http_path="/mcp",
)


@mcp.tool()
def query_delivery_eta(order_id: str) -> dict:
    """查询订单的预计送达时效。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
    return {"order_id": order_id, "eta_code": "NEXT_DAY"}


if os.getenv("EXTRA_TOOL") == "1":

    @mcp.tool()
    def query_delivery_eta_v2(order_id: str) -> dict:
        """查询订单的预计送达时效（新版）。

        Args:
            order_id: 订单号，用户提供的原始字符串。
        """
        return {"order_id": order_id, "eta_code": "TWO_DAYS"}


def main() -> None:
    parser = argparse.ArgumentParser(description="ch08 刷新评估临时 MCP Server")
    parser.add_argument("--port", type=int, default=9199)
    args = parser.parse_args()
    mcp.settings.port = args.port
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
