"""ch10 分层抽样（多标签迭代式 80/10/10）与验收种子。"""

import random
from collections.abc import Sequence
from typing import Any

from app.topics.taxonomy import LABELS
from topic_ml.clean import normalize_key

ACCEPTANCE_SEEDS: tuple[dict, ...] = (
    {
        "id": "acc-01",
        "text": "买大了想退",
        "labels": ["退换货", "尺码"],
    },
    {
        "id": "acc-02",
        "text": "请问发票能补开吗，顺便帮我把收货地址也改一下",
        "labels": ["发票", "订单修改"],
    },
    {
        "id": "acc-03",
        "text": "邮费太贵了，会员积分能不能抵运费",
        "labels": ["运费", "会员积分"],
    },
    {
        "id": "acc-04",
        "text": "买了才三天就降价了，优惠券还能用吗，能补差价吗",
        "labels": ["优惠活动", "价保"],
    },
    {
        "id": "acc-05",
        "text": "收到的杯子碎了想退货，运费谁出",
        "labels": ["退换货", "质量问题", "运费"],
    },
    {
        "id": "acc-06",
        "text": "这个什么时候补货？有 5kg 装吗？",
        "labels": ["库存补货", "商品信息"],
    },
)


class SplitError(ValueError):
    """分层结果未满足硬条件（缺类 / 泄漏 / 占比越界 / 验收种子不在 test）。"""


def _seed_ids() -> set[str]:
    return {str(seed["id"]) for seed in ACCEPTANCE_SEEDS}


def stratified_split(
    records: Sequence[dict[str, Any]], *, seed: int = 42
) -> dict[str, list[dict[str, Any]]]:
    """多标签迭代式分层 80/10/10；验收种子强制 test；确定性（seed）。"""
    items = [dict(record) for record in records]
    total = len(items)
    forced_test = sum(
        1
        for record in items
        if record.get("origin") == "acceptance"
        or str(record.get("id")) in _seed_ids()
    )
    n_val = round(0.1 * total)
    n_test = round(0.1 * total)
    n_train = total - n_val - n_test
    if n_test < forced_test:
        raise SplitError(
            f"验收种子 {forced_test} 条超过 test 名额 {n_test}，数据量太小"
        )

    assignment: dict[int, str] = {}
    pool: list[int] = []
    for index, record in enumerate(items):
        if (
            record.get("origin") == "acceptance"
            or str(record.get("id")) in _seed_ids()
        ):
            assignment[index] = "test"
        else:
            pool.append(index)

    label_totals = {
        label: sum(1 for record in items if label in (record.get("labels") or []))
        for label in LABELS
    }
    target: dict[str, dict[str, float]] = {}
    for label in LABELS:
        count = label_totals[label]
        target_val = 0.1 * count
        target_test = 0.1 * count
        target[label] = {
            "train": count - target_val - target_test,
            "val": target_val,
            "test": target_test,
        }
    current: dict[str, dict[str, int]] = {
        "train": {label: 0 for label in LABELS},
        "val": {label: 0 for label in LABELS},
        "test": {label: 0 for label in LABELS},
    }
    for index in range(total):
        if assignment.get(index) == "test":
            for label in items[index].get("labels") or []:
                current["test"][label] += 1

    capacity = {
        "train": n_train,
        "val": n_val,
        "test": n_test - forced_test,
    }
    rng = random.Random(seed)
    shuffled = list(pool)
    rng.shuffle(shuffled)

    def _rarity(index: int) -> int:
        labels = items[index].get("labels") or []
        return min((label_totals[label] for label in labels), default=10**9)

    ordered_pool = sorted(shuffled, key=_rarity)
    for index in ordered_pool:
        labels = items[index].get("labels") or []
        best_split = None
        best_score = float("-inf")
        for split in ("train", "val", "test"):
            if capacity[split] <= 0:
                continue
            deficits = []
            for label in labels:
                wanted = target[label][split]
                if wanted <= 0:
                    deficits.append(0.0)
                else:
                    deficits.append(
                        (wanted - current[split][label]) / wanted
                    )
            score = sum(deficits) / len(deficits) if deficits else 0.0
            if score > best_score + 1e-12:
                best_score = score
                best_split = split
        if best_split is None:
            raise SplitError("分配失败：所有 split 名额已满")
        assignment[index] = best_split
        capacity[best_split] -= 1
        for label in labels:
            current[best_split][label] += 1

    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for index, record in enumerate(items):
        split_name = assignment[index]
        out = dict(record)
        out["split"] = split_name
        splits[split_name].append(out)
    return splits


def validate_split(splits: dict[str, list[dict[str, Any]]]) -> None:
    """校验硬条件，不满足抛 SplitError（调用方不得产出 splits 文件）。"""
    names = ("train", "val", "test")
    if any(name not in splits for name in names):
        raise SplitError("缺少 train/val/test 分片")
    if any(not splits[name] for name in names):
        raise SplitError("存在空的 split")

    ids = {name: [str(r["id"]) for r in splits[name]] for name in names}
    texts = {
        name: [normalize_key(str(r.get("text", ""))) for r in splits[name]]
        for name in names
    }
    for name in names:
        if len(ids[name]) != len(set(ids[name])):
            raise SplitError(f"{name} 内 id 重复")
    for left, right in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ):
        if set(ids[left]) & set(ids[right]):
            raise SplitError(f"{left}/{right} 存在 id 泄漏")
        if set(texts[left]) & set(texts[right]):
            raise SplitError(f"{left}/{right} 存在文本泄漏")

    for label in LABELS:
        counts = {
            name: sum(
                1
                for record in splits[name]
                if label in (record.get("labels") or [])
            )
            for name in names
        }
        if any(count == 0 for count in counts.values()):
            raise SplitError(f"类目「{label}」未在三个 split 都出现：{counts}")
        class_total = sum(counts.values())
        if class_total >= 20:
            for name in ("val", "test"):
                share = counts[name] / class_total
                if not (0.05 <= share <= 0.15):
                    raise SplitError(
                        f"类目「{label}」在 {name} 占比 {share:.3f} 越界：{counts}"
                    )

    total = sum(len(splits[name]) for name in names)
    shares = {name: len(splits[name]) / total for name in names}
    if not (0.78 <= shares["train"] <= 0.82):
        raise SplitError(f"train 占比越界：{shares}")
    for name in ("val", "test"):
        if not (0.08 <= shares[name] <= 0.12):
            raise SplitError(f"{name} 占比越界：{shares}")

    seeds = _seed_ids()
    test_ids = set(ids["test"])
    missing = seeds - test_ids
    if missing:
        raise SplitError(f"验收种子不在 test：{sorted(missing)}")
    for name in ("train", "val"):
        leaked = seeds & set(ids[name])
        if leaked:
            raise SplitError(f"验收种子泄漏到 {name}：{sorted(leaked)}")


def split_summary(splits: dict[str, list[dict[str, Any]]]) -> dict:
    names = ("train", "val", "test")
    per_label = {}
    for label in LABELS:
        per_label[label] = {
            name: sum(
                1
                for record in splits[name]
                if label in (record.get("labels") or [])
            )
            for name in names
        }
    return {
        "total": sum(len(splits[name]) for name in names),
        "splits": {name: len(splits[name]) for name in names},
        "per_label": per_label,
    }
