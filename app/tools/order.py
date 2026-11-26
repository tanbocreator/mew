"""`query_order`：查订单（spec §5.3）。

数据是编的，接口是真的——将来接上订单系统，改的是这个文件里的函数体，
签名和 docstring 一行不动（签名就是 Prompt，动它要重跑评估）。

`lookup_order` 是 mock 订单的唯一数据源：`query_order` 工具与 ch06 的订单
选择器/退款子流程都走它，保证同一个订单号在任何入口都长出同一份数据。
`list_orders_for_user` 按 user_id 确定性派生订单列表，**不注册进
`ALL_TOOLS`**——它是槽位组件的数据源，不是模型能自由调用的工具。
"""

from datetime import date, timedelta

from langchain_core.tools import tool

from app.tools._mock import days_ago, rng_for, tracking_no

# 状态分档沿用电商的常见节点。刻意不放"已取消""退款中"这类分支状态：
# 一旦放进候选池，模型就会拿着一个"已取消"的订单去回答退款问题，
# 而我们没有配套的流程可讲。
_STATUSES = ("已付款", "已发货", "运输中", "已签收")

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

    原有字段（status / amount / created_at / tracking_no）的播种方式不变，
    保证 ch02–ch05 的输出不漂移；新字段用独立的 `order_meta` 流，混进
    原流会改变状态/金额/下单日期的取值。
    """
    rng = rng_for("order", order_id)
    status = rng.choice(_STATUSES)
    amount = round(rng.uniform(29, 899), 2)
    # 下单时间收在 20 天内：状态池里有"运输中""已签收"，配一个 90 天前
    # 下的单，模型照样会一字不差地念出来，但人一眼就看得出不对。
    created_at = days_ago(rng, 1, 20)

    meta = rng_for("order_meta", order_id)
    signed_days = meta.randint(0, 12)
    category = meta.choice(_ORDER_CATEGORIES)
    product = meta.choice(_ORDER_PRODUCTS)
    signed_at = (
        (date.today() - timedelta(days=signed_days)).isoformat()
        if status == "已签收"
        else None
    )

    return {
        "order_id": order_id,
        "status": status,
        "amount": amount,
        "created_at": created_at,
        "signed_at": signed_at,
        "category": category,
        "product": product,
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
