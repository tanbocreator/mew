"""评估指标是纯函数：错一个公式，整张报告的数字都不可信。

这些用例不追求覆盖面，只钉住三件最容易写错的事：匹配必须同时看
`(category, questions)` 与全部 `contains`、多证据的 Recall/MRR 是**题内先
平均**、引用有效性只认成对括号且编号必须落在证据范围内。
"""

import pytest

from app.rag.retrieval import RetrievedChunk
from eval.metrics import (
    ExpectedEvidence,
    citation_validity,
    claim_faithfulness,
    match_hit,
    mrr_at_k,
    parse_expected,
    recall_at_k,
)
from eval.prompts import render_faith_prompt


def _chunk(
    chunk_id: int,
    *,
    category="配送与运费",
    questions="运费标准",
    answer="满 99 元免运费，不满 99 元收 10 元配送费。",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=0.9,
        rerank_score=None,
        category=category,
        questions=questions,
        answer=answer,
        section_path=None,
        content_type="policy",
        is_key_clause=False,
    )


def _expected(key="配送与运费|运费标准", contains=("99", "10")) -> ExpectedEvidence:
    category, questions = key.split("|", 1)
    return ExpectedEvidence(
        key=key, category=category, questions=questions, contains=tuple(contains)
    )


def test_match_requires_key_and_all_contains():
    expected = _expected()
    assert match_hit(_chunk(1), expected) is True

    assert match_hit(_chunk(1, category="退货政策"), expected) is False
    assert match_hit(_chunk(1, questions="配送时效"), expected) is False
    assert match_hit(_chunk(1, answer="满 99 元免运费。"), expected) is False


def test_recall_at_k():
    first = _expected()
    second = _expected(key="退货政策|七天无理由退货", contains=("7 天",))
    ranked = [
        _chunk(1, category="其他", questions="其他"),
        _chunk(2),
        _chunk(3, category="退货政策", questions="七天无理由退货", answer="7 天内可退。"),
    ]
    expected = [first, second]

    assert recall_at_k(ranked, expected, k=1) == 0.0
    assert recall_at_k(ranked, expected, k=2) == 0.5
    assert recall_at_k(ranked, expected, k=3) == 1.0


def test_mrr_at_k_first_hit():
    first = _expected()
    second = _expected(key="退货政策|七天无理由退货", contains=("7 天",))
    ranked = [
        _chunk(1, category="其他", questions="其他"),
        _chunk(2),
        _chunk(3, category="退货政策", questions="七天无理由退货", answer="7 天内可退。"),
    ]

    # 第一个证据第一次出现在第 2 名（1/2），第二个在第 3 名（1/3），题内平均。
    assert mrr_at_k(ranked, [first, second], k=10) == pytest.approx((1 / 2 + 1 / 3) / 2)
    # 只看到第 1 名时两个都没命中。
    assert mrr_at_k(ranked, [first, second], k=1) == 0.0


def test_citation_validity_counts_both_bracket_styles():
    assert citation_validity("见[1]与【2】，以及[99]", 2) == (2, 3)


def test_citation_validity_no_citation_is_zero():
    assert citation_validity("没有任何引用", 3) == (0, 0)


def test_citation_validity_does_not_match_mixed_brackets():
    assert citation_validity("[1】是混搭，不算引用", 1) == (0, 0)


def test_claim_faithfulness_empty_is_one():
    assert claim_faithfulness([]) == 1.0


def test_claim_faithfulness_half():
    assert claim_faithfulness([True, False]) == pytest.approx(0.5)


def test_render_faith_prompt_numbers_evidence():
    prompt = render_faith_prompt(
        "邮费是多少",
        "满 99 元免运费[1]，偏远地区另收 20 元[2]。",
        [
            {
                "n": 1,
                "chunk_id": 11,
                "section_path": "配送与运费 > 运费标准",
                "question": "运费标准",
                "answer": "满 99 元免运费。",
            },
            {
                "n": 2,
                "chunk_id": 12,
                "section_path": "配送与运费 > 偏远地区",
                "question": "偏远地区包邮吗",
                "answer": "偏远地区不包邮。",
            },
        ],
    )

    assert "邮费是多少" in prompt
    assert "满 99 元免运费[1]" in prompt
    assert "[1]" in prompt and "[2]" in prompt
    assert "配送与运费 > 运费标准" in prompt
    assert "偏远地区不包邮" in prompt


def test_parse_expected_splits_on_first_pipe_only():
    expected = parse_expected(
        {
            "expected_evidence": [
                {"key": "售后政策 > 维修服务|寄回地址", "contains": ["示例路 88 号"]}
            ]
        }
    )
    assert expected == [
        ExpectedEvidence(
            key="售后政策 > 维修服务|寄回地址",
            category="售后政策 > 维修服务",
            questions="寄回地址",
            contains=("示例路 88 号",),
        )
    ]
