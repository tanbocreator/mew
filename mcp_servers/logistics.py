"""物流查询 MCP Server（ch08 spec §10）。

独立进程，Streamable HTTP。工具名 `query_logistics` 接管 ch02 内置的
同名工具；返回结构与订单共用 `mock_data.order.mock_order_timeline`，
单号与订单一致。返回内部码（`status_code`），翻人话交给客服系统引擎。
"""

import argparse
import os

from mcp.server.fastmcp import FastMCP

from mock_data.order import mock_order_timeline, tracking_no

_STATUS_CODE = {
    "已揽收": "PICKED_UP",
    "到达分拣中心": "SORTING",
    "运输中": "IN_TRANSIT",
    "派送中": "DELIVERING",
    "已签收": "SIGNED",
}


def _default_port() -> int:
    return int(os.getenv("MCP_LOGISTICS_PORT", "9101"))


mcp = FastMCP(
    "物流查询",
    host=os.getenv("MCP_LOGISTICS_HOST", "127.0.0.1"),
    port=_default_port(),
    streamable_http_path="/mcp",
)


@mcp.tool()
def query_logistics(order_id: str) -> dict:
    """查询订单的物流轨迹。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
    timeline = mock_order_timeline(order_id)
    return {
        "order_id": order_id,
        "tracking_no": tracking_no(order_id),
        "traces": [
            {
                "time": trace["time"],
                "status_code": _STATUS_CODE[trace["status"]],
            }
            for trace in timeline.traces
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="物流查询 MCP Server")
    parser.add_argument("--host", default=mcp.settings.host)
    parser.add_argument("--port", type=int, default=mcp.settings.port)
    args = parser.parse_args()
    mcp.settings.host = args.host
    mcp.settings.port = args.port
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
