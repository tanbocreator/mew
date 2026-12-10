"""订单与物流共用的确定性数据源（ch02 spec §5.3 / ch06）。

mock 是假的，但**不能是随机的**：模型在同一轮里可能既调 `query_order`
又调 `query_logistics`，用户也可能把同一句话问两遍。两次答案对不上，用户
当场就能看出这是编的——比"答不上来"更伤可信度。所以每个字段都从入参
播种，同一个入参永远长出同一份数据。

**种子用 `hashlib` 不用内置 `hash()`**：`hash()` 对字符串的结果受
`PYTHONHASHSEED` 影响，每个进程都不一样，重启一次服务答案就全变了，
而"数据会变"这件事在演示时才被发现。

**日期基准取"今天"而不是固定常量**：轨迹落在一个 2026 年写死的日子上，
看起来比假还假。代价是同一条轨迹跨天会跟着挪一天——对 mock 来说无所谓，
但**同一天内必须完全稳定**，所以时间只由入参和今天的日期决定，
不掺 `datetime.now()` 的时分秒。

ch08 起这份实现搬到 `mock_data/`：物流 MCP Server 是独立进程，不能再
import `app`（会把 DB / RAG 一起拖进来），但订单与物流必须继续共用
`mock_order_timeline`，否则 ch06 修过的「下单晚于签收」矛盾会回来。
"""

import hashlib
import random
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

# 分隔符不能用普通字符：'ab'+'c' 和 'a'+'bc' 会撞成同一个种子，
# 而这两个入参在业务上是完全不同的订单。用 ASCII 的 US（单元分隔符）。
_SEP = "\x1f"


def rng_for(*parts: str) -> random.Random:
    """按 salt + 入参派生一个独立的随机流。

    第一个参数当 salt 用：同一个订单号的"状态"和"金额"要来自不同的流，
    否则两个字段会随同一个种子同步变化（订单号一变，状态和金额的游标
    一起跳），看起来比真随机还假。
    """
    seed = hashlib.sha256(_SEP.join(parts).encode("utf-8")).digest()
    return random.Random(seed)


def tracking_no(order_id: str) -> str:
    """订单号 → 快递单号。

    `query_order` 和 `query_logistics` 都调这一个函数，单号因此天然一致。
    各自播种的话会得到两个不同的单号，而用户拿着对不上的数据来问是我们的锅。

    随机流必须**在循环外面**建：写成 `rng_for(...)` 在生成式里面，每次都
    用同一个种子重新播种，摇出来就是同一个数字重复 12 遍（`SF4444...`）——
    而"同入参同结果"那条测试照样绿，因为它是真的稳定。
    """
    rng = rng_for("tracking", order_id)
    return "SF" + "".join(str(rng.randint(0, 9)) for _ in range(12))


# ── 订单 / 物流共用时间线（ch06）────────────────────────────────────────
# 订单与物流各自播种会造出「11-26 下单、11-23 已签收」的矛盾，模型会当场
# 指出来。这里让两边读同一条时间线：订单的 created_at/status/signed_at 和
# 物流的 traces 都从这里派生。
LOGISTICS_STEPS = ("已揽收", "到达分拣中心", "运输中", "派送中", "已签收")

_STATUS_BY_PROGRESS = {
    2: "已发货",
    3: "运输中",
    4: "运输中",
    5: "已签收",
}


@dataclass(frozen=True)
class OrderTimeline:
    created_at: str
    status: str
    signed_at: str | None
    traces: list[dict]


def mock_order_timeline(order_id: str) -> OrderTimeline:
    """按订单号派生一条自洽的订单/物流时间线。

    - 下单日 6–20 天前；
    - 第一条轨迹在下单后第 1 天；
    - 进度 2–5：已发货 / 运输中 / 已签收；
    - 已签收时 signed_at 就是最后一条轨迹的日期。
    """
    rng = rng_for("order_timeline", order_id)
    created = date.today() - timedelta(days=rng.randint(6, 20))
    progress = rng.randint(2, len(LOGISTICS_STEPS))
    steps = LOGISTICS_STEPS[:progress]

    cursor = datetime.combine(
        created + timedelta(days=1), time(rng.randint(8, 20), 0)
    )
    traces: list[dict] = []
    for index, step in enumerate(steps):
        if index:
            cursor += timedelta(hours=rng.randint(3, 9))
        traces.append(
            {"time": cursor.strftime("%Y-%m-%d %H:%M"), "status": step}
        )

    status = _STATUS_BY_PROGRESS[progress]
    signed_at = traces[-1]["time"][:10] if status == "已签收" else None
    return OrderTimeline(
        created_at=created.isoformat(),
        status=status,
        signed_at=signed_at,
        traces=traces,
    )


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


def mock_order_facts(order_id: str) -> dict:
    """按订单号派生一份确定性的 mock 订单事实。

    `status / created_at / signed_at` 来自 `mock_order_timeline`，与
    物流轨迹共用同一条时间线；`amount / category / product` 各用独立
    随机流，互不影响。`app.tools.order.lookup_order` 与售后 MCP Server
    都从这里取数，保证同一个订单号在任何入口都长出同一份数据。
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
