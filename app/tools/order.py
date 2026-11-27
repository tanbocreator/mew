"""`query_order`：查订单（spec §5.3）。

数据是编的，接口是真的——将来接上订单系统，改的是这个文件里的函数体，
签名和 docstring 一行不动（签名就是 Prompt，动它要重跑评估）。

`lookup_order` 是 mock 订单的唯一数据源：`query_order` 工具与 ch06 的订单
选择器/退款子流程都走它，保证同一个订单号在任何入口都长出同一份数据。
`list_orders_for_user` 按 user_id 确定性派生订单列表，**不注册进
`ALL_TOOLS`**——它是槽位组件的数据源，不是模型能自由调用的工具。
"""

from langchain_core.tools import tool

from app.tools._mock import mock_order_timeline, rng_for, tracking_no

# ch06：退款判断需要品类（例外商品）与签收时间（7 天从签收起算）。
_ORDER_CATEGORIES = ("宠物食品", "宠物用品", "服饰", "数码配件", "家居")
_ORDER_PRODUCTS = (
    "全价冻干猫粮",
    "无谷低敏犬粮",
    "豆腐猫砂 原味",
    "膨润土猫砂 除臭型",
    "宠物自动饮水机",
    "逗猫棒 羽毛替换头",
    "益生菌调理粉",
    "驱虫滴剂 中型犬",
)


def lookup_order(order_id: str) -> dict:
    """按订单号派生一份确定性的 mock 订单。

    `status / created_at / signed_at` 来自 `mock_order_timeline`，与
    `query_logistics` 的轨迹共用同一条时间线；`amount / category / product`
    各用独立随机流，互不影响。
    """
    timeline = mock_order_timeline(order_id)
    amount_rng = rng_for("order_amount", order_id)
    meta = rng_for("order_meta", order_id)

    return {
        "order_id": order_id,
        "status": timeline.status,
        "amount": round(amount_rng.uniform(29, 899), 2),
        "created_at": timeline.created_at,
        "signed_at": timeline.signed_at,
        "category": meta.choice(_ORDER_CATEGORIES),
        "product": meta.choice(_ORDER_PRODUCTS),
        "tracking_no": tracking_no(order_id),
    }


def list_orders_for_user(user_id: str, limit: int = 3) -> list[dict]:
    """按 user_id 派生订单列表；同一个用户每次拿到同一组订单。

    订单号用 `SO` + 6 位数字，和用户手输的“1001”之类不冲突。列表里
    不允许重复——选择器上出现两张一样的卡片，用户点哪张都说不清。
    """
    rng = rng_for("user_orders", user_id)
    order_ids: list[str] = []
    target = max(1, limit)
    while len(order_ids) < target:
        order_id = f"SO{rng.randint(100000, 999999)}"
        if order_id not in order_ids:
            order_ids.append(order_id)
    return [lookup_order(order_id) for order_id in order_ids]


@tool
def query_order(order_id: str) -> dict:
    """查询订单的当前状态。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
    return lookup_order(order_id)
