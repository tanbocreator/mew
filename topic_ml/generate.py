"""ch10 模拟问题生成：确定性配额桶 + 去重补造。"""

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from app.topics.taxonomy import LABEL_INDEX, LABELS, OTHER
from topic_ml.clean import normalize_key

logger = logging.getLogger(__name__)

# spec §6.1 点名的 7 个多标签重点组合
_KEY_MULTI = (
    ("退换货", "尺码"),
    ("退换货", "质量问题"),
    ("运费", "会员积分"),
    ("优惠活动", "价保"),
    ("发票", "退换货"),
    ("物流", "订单修改"),
    ("保修维修", "质量问题"),
)
_EXTRA_MULTI = (
    ("退换货", "尺码", "运费"),
    ("发票", "订单修改", "退换货"),
    ("优惠活动", "会员积分", "支付"),
    ("物流", "订单修改", "运费"),
    ("保修维修", "质量问题", "退换货"),
)
# 边界硬例：单标签或易混标签组合（专打修/退、钱/货、补差价/券满减、规格/库存等）
_BOUNDARY = (
    ("保修维修",),
    ("退换货", "质量问题"),
    ("运费",),
    ("物流",),
    ("价保",),
    ("优惠活动",),
    ("商品信息",),
    ("库存补货",),
    ("账号",),
    ("会员积分",),
)

_MULTI_BUCKET_COUNT = 40
_BOUNDARY_COUNT_PER_BUCKET = 5
_MULTI_COUNT_PER_BUCKET = 5


def _canonical_combo(labels: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(labels, key=LABEL_INDEX.__getitem__))


def _multi_combos() -> list[tuple[str, ...]]:
    combos: list[tuple[str, ...]] = []
    seen: set[frozenset[str]] = set()
    for raw in (*_KEY_MULTI, *_EXTRA_MULTI):
        combo = _canonical_combo(raw)
        if frozenset(combo) not in seen:
            seen.add(frozenset(combo))
            combos.append(combo)
    # 「其他」只单独出现，不参与多标签组合
    specific = [label for label in LABELS if label != OTHER]
    for i in range(len(specific)):
        for j in range(i + 1, len(specific)):
            if len(combos) >= _MULTI_BUCKET_COUNT:
                return combos
            combo = _canonical_combo((specific[i], specific[j]))
            if frozenset(combo) in seen:
                continue
            seen.add(frozenset(combo))
            combos.append(combo)
    return combos


def build_generation_buckets() -> list[dict[str, Any]]:
    """返回 1100 条模拟语料的确定性配额桶（单标签 850 / 多标签 200 / 边界 50）。"""
    buckets: list[dict[str, Any]] = []
    for label in LABELS:
        buckets.append(
            {
                "bucket": f"single:{label}",
                "hint_labels": (label,),
                "count": 50,
            }
        )
    combos = _multi_combos()
    if len(combos) != _MULTI_BUCKET_COUNT:
        raise RuntimeError(f"多标签组合数应为 {_MULTI_BUCKET_COUNT}，实际 {len(combos)}")
    for combo in combos:
        buckets.append(
            {
                "bucket": "multi:" + "+".join(combo),
                "hint_labels": combo,
                "count": _MULTI_COUNT_PER_BUCKET,
            }
        )
    for raw in _BOUNDARY:
        combo = _canonical_combo(raw)
        buckets.append(
            {
                "bucket": "boundary:" + "+".join(combo),
                "hint_labels": combo,
                "count": _BOUNDARY_COUNT_PER_BUCKET,
            }
        )
    return buckets


async def generate_all(
    buckets: Sequence[dict[str, Any]],
    generate_fn: Callable[[dict[str, Any], int], Awaitable[list[str]]],
    existing_keys: set[str],
    *,
    start_seq: int = 1,
    max_rounds: int = 3,
) -> list[dict[str, Any]]:
    """按桶生成、归一化去重并补造（最多 max_rounds 轮）；返回 syn-0001 起的记录。"""
    seen = set(existing_keys)
    records: list[dict[str, Any]] = []
    seq = start_seq
    for bucket in buckets:
        target = int(bucket["count"])
        collected: list[str] = []
        for _ in range(max_rounds):
            need = target - len(collected)
            if need <= 0:
                break
            try:
                candidates = await generate_fn(bucket, need)
            except Exception as exc:  # noqa: BLE001 - 单轮失败继续重试，缺口由调用方打印
                logger.warning("造题失败 bucket=%s：%s", bucket["bucket"], exc)
                continue
            for raw in candidates or []:
                text = str(raw).strip()
                if not text:
                    continue
                key = normalize_key(text)
                if not key or key in seen:
                    continue
                seen.add(key)
                collected.append(text)
                if len(collected) >= target:
                    break
        for text in collected:
            records.append(
                {
                    "id": f"syn-{seq:04d}",
                    "text": text,
                    "bucket": bucket["bucket"],
                    "hint_labels": list(bucket["hint_labels"]),
                }
            )
            seq += 1
    return records
