"""40 题评估集的结构哨兵。

评估集的正确性靠人工标注，这里只钉**改了会静默让报告失真**的结构事实：
题目数量、桶与难度的分布、负例真的不可答、负例题面真的不在知识库里。
少了这些，报告里的 Recall/MRR 照样能算出来，只是算的不是我们以为的东西。
"""

import json
from collections import Counter
from pathlib import Path

from app.rag.chunker import chunk_markdown

BENCH = Path("eval/rag_bench.jsonl")
DOCS = Path("knowledge")


def _items() -> list[dict]:
    lines = [line for line in BENCH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_四十题_结构与数量():
    items = _items()
    assert len(items) == 40

    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids)), "id 必须全局唯一"

    assert Counter(item["bucket"] for item in items) == {
        "A_policy": 10,
        "B_model": 8,
        "C_colloquial": 10,
        "D_negative": 6,
        "E_multi": 6,
    }
    assert Counter(item["difficulty"] for item in items) == {
        "easy": 14,
        "medium": 18,
        "hard": 8,
    }

    for bucket in {item["bucket"] for item in items}:
        assert any(
            item["bucket"] == bucket and item["difficulty"] == "hard"
            for item in items
        ), f"{bucket} 至少要有一道 hard"


def test_负例没有_expected_evidence_且不可答():
    negatives = [item for item in _items() if not item["answerable"]]
    assert len(negatives) == 6
    for item in negatives:
        assert item["bucket"] == "D_negative", item["id"]
        assert item["expected_evidence"] == [], item["id"]
        assert item["answer_points"] == [], item["id"]

    for item in _items():
        if item["answerable"]:
            assert item["expected_evidence"], f"正例 {item['id']} 缺 ground truth"
            assert item["answer_points"], f"正例 {item['id']} 缺 answer_points"


def test_负例题面不出现在知识文档里():
    """「库里没有」是拒答验收的前提，不能被我们自己写没。"""
    docs = [path.read_text(encoding="utf-8") for path in DOCS.glob("*.md")]
    for item in _items():
        if item["answerable"]:
            continue
        assert all(item["query"] not in doc for doc in docs), item["query"]


def test_正例每条_expected_的_key_形如_category_questions_且_contains_非空():
    for item in _items():
        if not item["answerable"]:
            continue
        for evidence in item["expected_evidence"]:
            key = evidence["key"]
            assert key.count("|") == 1, f"{item['id']} 的 key 不是 category|questions：{key}"
            category, questions = key.split("|")
            assert category.strip() and questions.strip(), item["id"]
            contains = evidence["contains"]
            assert contains and all(
                isinstance(part, str) and part.strip() for part in contains
            ), item["id"]


def test_category_字段只为三条过滤用例填写():
    filled = {item["id"]: item["category"] for item in _items() if item["category"]}
    assert filled == {
        "A01": "配送与运费",
        "B01": "型号与参数",
        "E04": "型号与参数",
    }


def test_正例的_ground_truth_都能在真实切块里找到():
    """`key` 与 `contains` 必须对得上真实切块，否则 Recall 永远算不对。

    这条跑的是生产切块函数（纯函数，不碰库、不碰网络），不是另写一套
    字符串匹配：评估集和被测系统必须共享同一个「chunk 长什么样」的定义，
    否则改切块逻辑后报告会静默失真。
    """
    chunks = []
    for path in sorted(DOCS.glob("*.md")):
        chunks.extend(
            chunk_markdown(
                path.read_text(encoding="utf-8"), fallback_title=path.stem
            )
        )
    by_key: dict[str, list] = {}
    for chunk in chunks:
        by_key.setdefault(f"{chunk.category}|{chunk.questions}", []).append(chunk)

    for item in _items():
        if not item["answerable"]:
            continue
        for evidence in item["expected_evidence"]:
            key = evidence["key"]
            matched = by_key.get(key, [])
            assert matched, f"{item['id']} 的 key {key!r} 没有对应 chunk"
            for token in evidence["contains"]:
                assert any(
                    token in chunk.answer or token in chunk.questions
                    for chunk in matched
                ), f"{item['id']} 的 {key!r} 缺 {token!r}"
