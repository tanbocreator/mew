"""`query_order`：查订单（spec §5.3）。

数据是编的，接口是真的——将来接上订单系统，改的是这个文件里的函数体，
签名和 docstring 一行不动（签名就是 Prompt，动它要重跑评估）。
"""

from langchain_core.tools import tool

from app.tools._mock import days_ago, rng_for, tracking_no

# 状态分档沿用电商的常见节点。刻意不放"已取消""退款中"这类分支状态：
# 一旦放进候选池，模型就会拿着一个"已取消"的订单去回答退款问题，
# 而我们没有配套的流程可讲。
_STATUSES = ("已付款", "已发货", "运输中", "已签收")


@tool
def query_order(order_id: str) -> dict:
    """查询订单的当前状态。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
    rng = rng_for("order", order_id)
    return {
        "order_id": order_id,
        "status": rng.choice(_STATUSES),
        "amount": round(rng.uniform(29, 899), 2),
        # 下单时间收在 20 天内：状态池里有"运输中""已签收"，配一个 90 天前
        # 下的单，模型照样会一字不差地念出来，但人一眼就看得出不对。
        "created_at": days_ago(rng, 1, 20),
        "tracking_no": tracking_no(order_id),
    }
