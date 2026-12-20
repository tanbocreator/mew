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


# ── Task 7：预标 / 抽审 / 分层 / 增强 ──

import copy
import random

from topic_ml.augment import SYNONYMS, augment_text, augment_training
from topic_ml.label import prelabel_records
from topic_ml.review import (
    apply_error_review_corrections,
    apply_spotcheck_corrections,
    render_error_review_section,
    render_spotcheck_md,
    select_spotcheck,
)
from topic_ml.split import (
    ACCEPTANCE_SEEDS,
    SplitError,
    split_summary,
    stratified_split,
    validate_split,
)


@pytest.mark.asyncio
async def test_prelabel_batch_success_and_canonical_order():
    records = [
        {"id": "a", "origin": "real", "text": "买大了想退"},
        {"id": "b", "origin": "real", "text": "你们老板是谁"},
        {"id": "c", "origin": "synthetic", "text": "邮费多少", "bucket": "single:运费"},
    ]
    calls = []

    async def label_fn(items):
        calls.append(list(items))
        return {
            "a": ["尺码", "退换货"],
            "b": ["其他"],
            "c": ["运费"],
        }

    labeled, errors = await prelabel_records(records, label_fn)
    assert errors == []
    assert [r["id"] for r in labeled] == ["a", "b", "c"]
    assert labeled[0]["labels"] == ["退换货", "尺码"]
    assert labeled[0]["prelabels"] == ["退换货", "尺码"]
    assert labeled[0]["corrected"] is False
    assert labeled[2]["bucket"] == "single:运费"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_prelabel_retries_batch_once_then_single():
    records = [
        {"id": "a", "origin": "real", "text": "退货运费谁出"},
        {"id": "b", "origin": "real", "text": "发票怎么开"},
    ]

    async def flaky_batch(items):
        if len(items) > 1 and flaky_batch.batch_calls == 0:
            flaky_batch.batch_calls += 1
            raise RuntimeError("临时失败")
        if len(items) > 1:
            flaky_batch.batch_calls += 1
        return {item_id: ["运费"] for item_id, _ in items}

    flaky_batch.batch_calls = 0
    labeled, errors = await prelabel_records(records, flaky_batch)
    assert errors == []
    assert [r["id"] for r in labeled] == ["a", "b"]
    assert flaky_batch.batch_calls == 2


@pytest.mark.asyncio
async def test_prelabel_falls_back_to_single_and_records_errors():
    records = [
        {"id": "a", "origin": "real", "text": "q1"},
        {"id": "b", "origin": "real", "text": "q2"},
        {"id": "c", "origin": "real", "text": "q3"},
    ]
    calls = []

    async def label_fn(items):
        calls.append([item_id for item_id, _ in items])
        if len(items) > 1:
            raise RuntimeError("批量挂了")
        item_id = items[0][0]
        if item_id == "b":
            raise RuntimeError("单条也挂了")
        return {item_id: ["物流"]}

    labeled, errors = await prelabel_records(records, label_fn)
    assert [r["id"] for r in labeled] == ["a", "c"]
    assert [e["id"] for e in errors] == ["b"]
    assert "单条也挂了" in errors[0]["error"]
    # 2 次整批 + 3 次单条
    assert calls == [["a", "b", "c"], ["a", "b", "c"], ["a"], ["b"], ["c"]]


@pytest.mark.asyncio
async def test_prelabel_invalid_labels_triggers_single_retry():
    records = [
        {"id": "a", "origin": "real", "text": "q1"},
        {"id": "b", "origin": "real", "text": "q2"},
    ]

    async def label_fn(items):
        if len(items) > 1:
            return {"a": ["其他", "退换货"], "b": ["物流"]}
        item_id = items[0][0]
        return {item_id: ["退换货"] if item_id == "a" else ["物流"]}

    labeled, errors = await prelabel_records(records, label_fn)
    assert errors == []
    assert [r["labels"] for r in labeled] == [["退换货"], ["物流"]]


def _split_fixture():
    records = []
    idx = 0
    for label in LABELS:
        for i in range(20):
            idx += 1
            records.append(
                {
                    "id": f"syn-{idx:04d}",
                    "origin": "synthetic",
                    "text": f"{label}问题{i}",
                    "labels": [label],
                }
            )
    specific = [label for label in LABELS if label != OTHER]
    for i in range(60):
        a = specific[i % len(specific)]
        b = specific[(i * 5 + 3) % len(specific)]
        if a == b:
            b = specific[(i + 1) % len(specific)]
        idx += 1
        records.append(
            {
                "id": f"syn-{idx:04d}",
                "origin": "synthetic",
                "text": f"多诉求问题{i}",
                "labels": ["退换货", "尺码"] if i % 7 == 0 else [a, b],
            }
        )
    for i in range(10):
        idx += 1
        records.append(
            {
                "id": f"real-{idx:04d}",
                "origin": "real",
                "text": f"真实问题{i}",
                "labels": [specific[i % len(specific)]],
            }
        )
    for seed in ACCEPTANCE_SEEDS:
        records.append(
            {
                "id": seed["id"],
                "origin": "acceptance",
                "text": seed["text"],
                "labels": list(seed["labels"]),
                "prelabels": list(seed["labels"]),
                "corrected": False,
            }
        )
    return records


def test_stratified_split_properties():
    records = _split_fixture()
    snapshot = copy.deepcopy(records)
    splits = stratified_split(records, seed=42)
    validate_split(splits)
    assert records == snapshot  # 不修改入参

    again = stratified_split(records, seed=42)
    assert splits == again

    ids = {k: {r["id"] for r in v} for k, v in splits.items()}
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])

    texts = {k: {normalize_key(r["text"]) for r in v} for k, v in splits.items()}
    assert not (texts["train"] & texts["val"])
    assert not (texts["train"] & texts["test"])
    assert not (texts["val"] & texts["test"])

    for label in LABELS:
        counts = {
            k: sum(1 for r in v if label in r["labels"])
            for k, v in splits.items()
        }
        assert all(c >= 1 for c in counts.values()), (label, counts)
        total = sum(counts.values())
        if total >= 20:
            assert 0.05 <= counts["val"] / total <= 0.15, (label, counts)
            assert 0.05 <= counts["test"] / total <= 0.15, (label, counts)

    assert {r["id"] for r in splits["test"] if r["origin"] == "acceptance"} == {
        seed["id"] for seed in ACCEPTANCE_SEEDS
    }
    summary = split_summary(splits)
    assert summary["total"] == len(records)
    assert summary["splits"]["train"] + summary["splits"]["val"] + summary["splits"]["test"] == len(records)
    assert list(summary["per_label"]) == list(LABELS)


def test_validate_split_rejects_bad_splits():
    splits = stratified_split(_split_fixture(), seed=42)

    missing_class = copy.deepcopy(splits)
    missing_class["val"] = [
        r for r in missing_class["val"] if "评价" not in r["labels"]
    ]
    with pytest.raises(SplitError):
        validate_split(missing_class)

    leaked = copy.deepcopy(splits)
    leaked["val"].append(dict(leaked["train"][0]))
    with pytest.raises(SplitError):
        validate_split(leaked)

    seed_in_train = copy.deepcopy(splits)
    moved = next(r for r in seed_in_train["test"] if r["id"] == "acc-01")
    seed_in_train["test"].remove(moved)
    moved["split"] = "train"
    seed_in_train["train"].append(moved)
    with pytest.raises(SplitError):
        validate_split(seed_in_train)

    skewed = copy.deepcopy(splits)
    wuliu_train = [r for r in skewed["train"] if "物流" in r["labels"]]
    for record in wuliu_train[: max(1, len(wuliu_train) - 2)]:
        skewed["train"].remove(record)
        record["split"] = "val"
        skewed["val"].append(record)
    with pytest.raises(SplitError):
        validate_split(skewed)


def _spotcheck_fixture():
    records = []
    idx = 0
    for label in LABELS:
        for i in range(3):
            idx += 1
            records.append(
                {
                    "id": f"syn-{idx:04d}",
                    "origin": "synthetic",
                    "text": f"{label}问题{i}",
                    "labels": [label],
                    "prelabels": [label],
                    "corrected": False,
                }
            )
    for i in range(12):
        idx += 1
        records.append(
            {
                "id": f"syn-{idx:04d}",
                "origin": "synthetic",
                "text": f"多标签问题{i}",
                "labels": ["退换货", "尺码"],
                "prelabels": ["退换货", "尺码"],
                "corrected": False,
            }
        )
    for i in range(10):
        idx += 1
        records.append(
            {
                "id": f"syn-{idx:04d}",
                "origin": "synthetic",
                "text": f"边界问题{i}",
                "labels": ["运费"],
                "prelabels": ["运费"],
                "corrected": False,
                "bucket": "boundary:运费",
            }
        )
    for i in range(6):
        idx += 1
        records.append(
            {
                "id": f"real-{idx:04d}",
                "origin": "real",
                "text": f"真实问题{i}",
                "labels": ["其他"],
                "prelabels": ["其他"],
                "corrected": False,
            }
        )
    for seed in ACCEPTANCE_SEEDS:
        records.append(
            {
                "id": seed["id"],
                "origin": "acceptance",
                "text": seed["text"],
                "labels": list(seed["labels"]),
                "prelabels": list(seed["labels"]),
                "corrected": False,
            }
        )
    return records


def test_select_spotcheck_constraints_and_determinism():
    records = _spotcheck_fixture()
    sampled = select_spotcheck(records, n=40, seed=42)
    assert sampled == select_spotcheck(records, n=40, seed=42)
    assert len(sampled) == 40
    assert len({r["id"] for r in sampled}) == 40
    assert all(r["origin"] != "acceptance" for r in sampled)
    covered = {label for r in sampled for label in r["labels"]}
    assert covered == set(LABELS)
    assert sum(1 for r in sampled if len(r["labels"]) >= 2) >= 10
    assert sum(1 for r in sampled if str(r.get("bucket", "")).startswith("boundary:")) >= 8
    assert sum(1 for r in sampled if r["origin"] == "real") >= 4
    md = render_spotcheck_md(sampled)
    assert all(label in md for label in LABELS)
    assert "spotcheck_corrections.json" in md


def test_apply_spotcheck_corrections_and_validation():
    records = [
        {"id": "s1", "origin": "real", "text": "q1", "prelabels": ["退换货"], "labels": ["退换货"], "corrected": False},
        {"id": "s2", "origin": "real", "text": "q2", "prelabels": ["其他"], "labels": ["其他"], "corrected": False},
        {"id": "s3", "origin": "real", "text": "q3", "prelabels": ["运费"], "labels": ["运费"], "corrected": False},
        {"id": "u1", "origin": "real", "text": "q4", "prelabels": ["物流"], "labels": ["物流"], "corrected": False},
    ]
    snapshot = copy.deepcopy(records)
    updated, report = apply_spotcheck_corrections(
        records, {"s1": ["尺码", "退换货"], "s2": ["其他"]}, {"s1", "s2", "s3"}
    )
    assert records == snapshot
    assert updated[0]["labels"] == ["退换货", "尺码"]
    assert updated[0]["corrected"] is True
    assert updated[1]["corrected"] is False
    assert updated[2] == snapshot[2]
    assert updated[3] == snapshot[3]
    assert report["sampled"] == 3
    assert report["corrected"] == 1
    assert report["agreement_rate"] == round(2 / 3, 4)
    assert report["corrected_ids"] == ["s1"]
    assert report["corrections"] == {"s1": ["退换货", "尺码"], "s2": ["其他"]}
    assert report["applied_at"]

    again, report2 = apply_spotcheck_corrections(updated, {}, {"s1", "s2", "s3"})
    assert again[0]["labels"] == ["退换货"]  # 幂等回退到预标
    assert again[0]["corrected"] is False
    assert report2["corrected"] == 0

    for bad in (
        {"u1": ["物流"]},
        {"s1": ["不存在"]},
        {"s1": ["其他", "退换货"]},
    ):
        with pytest.raises(ValueError):
            apply_spotcheck_corrections(records, bad, {"s1", "s2", "s3"})


def test_apply_error_review_corrections_and_validation():
    rows = [
        {"id": "e1", "text": "q1", "gold": ["退换货"], "pred": ["物流"]},
        {"id": "e2", "text": "q2", "gold": ["尺码"], "pred": ["退换货"]},
        {"id": "e3", "text": "q3", "gold": ["运费"], "pred": ["运费", "物流"]},
    ]
    report = apply_error_review_corrections(
        {
            "e1": {"verdict": "model_wrong"},
            "e2": {"verdict": "label_wrong", "corrected_labels": ["尺码", "退换货"]},
        },
        rows,
    )
    assert report["total_errors"] == 3
    assert report["reviewed"] == 2
    assert report["model_wrong"] == 1
    assert report["label_wrong"] == 1
    assert report["items"][1]["corrected_labels"] == ["退换货", "尺码"]

    for bad in (
        {"zzz": {"verdict": "model_wrong"}},
        {"e1": {"verdict": "whatever"}},
        {"e1": {"verdict": "label_wrong"}},
        {"e1": {"verdict": "label_wrong", "corrected_labels": ["不存在"]}},
    ):
        with pytest.raises(ValueError):
            apply_error_review_corrections(bad, rows)

    assert "待人工复核" in render_error_review_section(None)
    section = render_error_review_section(report)
    assert "model_wrong" in section and "label_wrong" in section


def test_augment_text_synonyms_and_templates():
    assert len(SYNONYMS) >= 60
    outputs = {
        augment_text("邮费太贵了", random.Random(seed)) for seed in range(40)
    }
    outputs.discard(None)
    assert outputs
    assert any(("运费" in out or "快递费" in out) for out in outputs)
    assert any(
        out.startswith(("请问", "你好", "想问下", "麻烦问下"))
        or "呢？" in out
        or "可以吗" in out
        or "如何" in out
        or "怎样" in out
        for out in outputs
    )
    assert all("贵" in out for out in outputs)
    assert augment_text("   ", random.Random(1)) is None


def test_augment_training_only_train_and_collision_skip():
    train = [
        {"id": "syn-0001", "text": "邮费太贵了", "labels": ["运费"]},
        {"id": "syn-0002", "text": "发票怎么开", "labels": ["发票"]},
        {"id": "syn-0003", "text": "买大了想退", "labels": ["退换货", "尺码"]},
    ]
    snapshot = copy.deepcopy(train)
    augmented, summary = augment_training(train, forbidden_keys=set(), seed=42)
    assert train == snapshot
    assert summary["input"] == 3
    assert summary["generated"] == len(augmented) == 3
    for original, item in zip(train, augmented):
        assert item["id"] == "aug-" + original["id"]
        assert item["augmented_from"] == original["id"]
        assert item["labels"] == original["labels"]
        assert item["text"] != original["text"]

    again, _ = augment_training(train, forbidden_keys=set(), seed=42)
    assert again == augmented

    first_text = augmented[0]["text"]
    skipped, summary2 = augment_training(
        train[:1], forbidden_keys={normalize_key(first_text)}, seed=42
    )
    assert skipped == []
    assert summary2["skipped_collision"] == 1
