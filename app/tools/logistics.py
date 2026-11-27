"""`query_logistics`：查物流轨迹（spec §5.3）。

**收的是订单号不是快递单号**——这是"只做单轮"逼出来的：拿快递单号当参数，
模型必须先调 `query_order` 才能拿到它，那就成了两轮。参数必须是用户在
一句话里能直接给出的东西。单号由 `_mock.tracking_no` 从订单号派生，
所以和 `query_order` 给的永远是同一个。

轨迹与订单状态共用 `_mock.mock_order_timeline`：下单日早于第一条轨迹，
已签收时最后一条轨迹的日期就是订单的 `signed_at`。ch05 验收里模型曾指出
「11-26 下单、11-23 已签收」的矛盾，这个共用时间线就是修复。
"""

from langchain_core.tools import tool

from app.tools._mock import mock_order_timeline, tracking_no


@tool
def query_logistics(order_id: str) -> dict:
    """查询订单的物流轨迹。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
    timeline = mock_order_timeline(order_id)
    return {
        "order_id": order_id,
        "tracking_no": tracking_no(order_id),
        "traces": timeline.traces,
    }
