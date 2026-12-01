"""ch06 意图标注集的结构校验；不打模型。"""

import json
from collections import Counter
from pathlib import Path

from app.prompts.intent import Intent

SAMPLES = Path("eval/ch06_intent_samples.jsonl")


def _load():
    return [
        json.loads(line)
        for line in SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_samples_are_valid_and_cover_all_intents():
    rows = _load()

    assert len(rows) >= 40
    assert all(set(row) == {"text", "intent", "note"} for row in rows)
    assert all(row["text"].strip() for row in rows)
    assert all(row["note"].strip() for row in rows)
    assert len({row["text"] for row in rows}) == len(rows)

    counts = Counter(row["intent"] for row in rows)
    assert set(counts) == {intent.value for intent in Intent}
    assert counts["其他"] >= 6
    assert min(counts.values()) >= 4


def test_samples_include_boundary_pairs():
    rows = _load()
    texts = {row["text"]: row["intent"] for row in rows}

    assert texts["物流信息三天没更新了"] == "物流"
    assert texts["订单还没发货，能取消吗"] == "订单"
    assert texts["退款三天了还没到账"] == "退款退货"
    assert texts["退款拖了一周，我要投诉"] == "投诉"
    assert texts["商品用了两天就坏了"] == "售后"
