"""兼容层：确定性 mock 数据源已搬迁到 `mock_data.order`（ch08）。

MCP Server 是独立进程，不能再 import `app`（会把 DB / RAG 拖进来）；但
订单与物流必须继续共用同一条时间线。实现归 `mock_data/`，这里只做
re-export，旧 import 不破。
"""

from mock_data.order import (
    LOGISTICS_STEPS,
    _SEP,
    _STATUS_BY_PROGRESS,
    OrderTimeline,
    mock_order_facts,
    mock_order_timeline,
    rng_for,
    tracking_no,
)

__all__ = [
    "LOGISTICS_STEPS",
    "OrderTimeline",
    "mock_order_facts",
    "mock_order_timeline",
    "rng_for",
    "tracking_no",
]
