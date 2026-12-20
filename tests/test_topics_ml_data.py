"""ch10 离线数据管道纯函数与流程测试（本任务：造题桶 / generate_all / 清洗去重）。"""

import pytest

from app.topics.taxonomy import LABELS, OTHER
from topic_ml.clean import clean_records, dedupe_records, normalize_key
from topic_ml.generate import build_generation_buckets, generate_all


def test_bucket_plan():
    buckets = build_generation_buckets()
    assert sum(b["count"] for b in buckets) == 1100
    singles = [b for b in buckets if b["bucket"].startswith("single:")]
    assert len(singles) == 17 and all(b["count"] == 50 for b in singles)
    assert sum(b["count"] for b in buckets if b["bucket"].startswith("multi:")) == 200
    assert sum(b["count"] for b in buckets if b["bucket"].startswith("boundary:")) == 50
    multi_labels = [
        label
        for b in buckets
        if b["bucket"].startswith("multi:")
        for label in b["hint_labels"]
    ]
    # 其他只单独出现，不能进多标签组合（taxonomy 硬规则）
    assert set(multi_labels) == set(LABELS) - {OTHER}
    assert OTHER not in multi_labels
    combos = {
        frozenset(b["hint_labels"])
        for b in buckets
        if b["bucket"].startswith("multi:")
    }
    for pair in [
        {"退换货", "尺码"},
        {"退换货", "质量问题"},
        {"运费", "会员积分"},
        {"优惠活动", "价保"},
        {"发票", "退换货"},
        {"物流", "订单修改"},
        {"保修维修", "质量问题"},
    ]:
        assert pair in combos


@pytest.mark.asyncio
async def test_generate_all_dedupes_and_tops_up():
    buckets = [
        {"bucket": "single:运费", "hint_labels": ("运费",), "count": 4},
    ]
    calls: list[tuple[str, int]] = []

    async def fake_gen(bucket, count):
        calls.append((bucket["bucket"], count))
        if len(calls) == 1:
            # 第一轮：已有的、重复的、空文本
            return ["邮费怎么算", "邮费怎么算！", "   ", "已经存在的问题"]
        return ["运费多少钱"] * 2 + ["包邮吗", "退货运费谁出"]
        # 第二轮里第一个重复，后两个新

    records = await generate_all(
        buckets, fake_gen, existing_keys={normalize_key("已经存在的问题")}
    )
    assert calls[0] == ("single:运费", 4)
    assert [r["text"] for r in records] == [
        "邮费怎么算",
        "运费多少钱",
        "包邮吗",
        "退货运费谁出",
    ]
    assert [r["id"] for r in records] == [
        "syn-0001",
        "syn-0002",
        "syn-0003",
        "syn-0004",
    ]
    assert all(r["bucket"] == "single:运费" for r in records)
    assert all(r["hint_labels"] == ["运费"] for r in records)
    keys = [normalize_key(r["text"]) for r in records]
    assert len(keys) == len(set(keys))


def test_normalize_key_and_dedupe_priority():
    assert normalize_key("买大了想退！") == normalize_key(" 买大了想退 ")
    kept, dropped = dedupe_records(
        [
            {"id": "syn-1", "origin": "synthetic", "raw_text": "订单 1001 能退吗"},
            {"id": "real-1", "origin": "real", "raw_text": "订单-1001 能退吗"},
        ]
    )
    assert [r["id"] for r in kept] == ["real-1"]
    assert [r["id"] for r in dropped] == ["syn-1"]


@pytest.mark.asyncio
async def test_clean_records_llm_and_fallback():
    records = [
        {"id": "r1", "origin": "real", "raw_text": "退获怎么办"},
        {"id": "r2", "origin": "real", "raw_text": "邮费多少"},
        {"id": "r3", "origin": "synthetic", "raw_text": "发瞟怎么开", "bucket": "b"},
        {"id": "r4", "origin": "synthetic", "raw_text": "退货运费谁出", "bucket": "b"},
        {"id": "r5", "origin": "real", "raw_text": "   "},
    ]
    batches = 0

    async def cleaner(items):
        nonlocal batches
        batches += 1
        if batches == 1:
            return {"r1": "退货怎么办"}  # r2 缺失 → 回退
        raise RuntimeError("整批失败")  # r3/r4 整批回退

    cleaned, summary = await clean_records(records, cleaner, batch_size=2)
    assert [r["id"] for r in cleaned] == ["r1", "r2", "r3", "r4"]
    assert cleaned[0]["text"] == "退货怎么办"
    assert cleaned[0]["raw_text"] == "退获怎么办"
    assert cleaned[1]["text"] == "邮费多少"
    assert cleaned[2]["text"] == "发瞟怎么开"
    assert cleaned[2]["bucket"] == "b"
    assert summary == {
        "total_input": 5,
        "llm_changed": 1,
        "fallback": 3,
        "dropped_empty": 1,
    }
