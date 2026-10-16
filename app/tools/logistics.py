"""`query_logistics`：查物流轨迹（spec §5.3）。

**收的是订单号不是快递单号**——这是"只做单轮"逼出来的：拿快递单号当参数，
模型必须先调 `query_order` 才能拿到它，那就成了两轮。参数必须是用户在
一句话里能直接给出的东西。单号由 `_mock.tracking_no` 从订单号派生，
所以和 `query_order` 给的永远是同一个。
"""

from datetime import timedelta

from langchain_core.tools import tool

from app.tools._mock import rng_for, today_at, tracking_no

# 轨迹节点按顺序推进，取前 N 个。顺序不能打乱：时序倒流的轨迹会让模型
# 在回答里露馅（"已于 10:00 签收，将于 12:00 派送"）。
_STEPS = ("已揽收", "到达分拣中心", "运输中", "派送中", "已签收")


@tool
def query_logistics(order_id: str) -> dict:
    """查询订单的物流轨迹。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
    rng = rng_for("logistics", order_id)
    steps = _STEPS[: rng.randint(2, len(_STEPS))]

    # 起点往前推 len(steps) 天，每步往后走几小时——保证 strictly increasing
    # 且全在过去。用固定的小时增量而不是再摇一次骰子，是为了不让"随机"
    # 有机会把后一步排到前一步前面去。
    cursor = today_at(rng, 8, 20, day_offset=-len(steps))
    traces = []
    for step in steps:
        cursor += timedelta(hours=rng.randint(3, 9))
        traces.append({"time": cursor.strftime("%Y-%m-%d %H:%M"), "status": step})

    return {
        "order_id": order_id,
        "tracking_no": tracking_no(order_id),
        "traces": traces,
    }
