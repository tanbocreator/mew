"""三个 mock 工具的确定性数据源（spec §5.3）。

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


def days_ago(rng: random.Random, low: int, high: int) -> str:
    """N 天前的日期（`YYYY-MM-DD`）。只到天，不含时分秒。"""
    return (date.today() - timedelta(days=rng.randint(low, high))).isoformat()


def today_at(rng: random.Random, hour_low: int, hour_high: int, day_offset: int = 0) -> datetime:
    """今天的某个整点（可偏移若干天）。

    时分秒一律给 0：掺进 `datetime.now()` 的话，两次相隔一分钟的调用就会
    得出两条不同的轨迹，"同入参同结果"当场破功。
    """
    day = date.today() + timedelta(days=day_offset)
    return datetime.combine(day, time(rng.randint(hour_low, hour_high), 0))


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
