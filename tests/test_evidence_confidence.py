"""evidence_confidence 纯函数：三个信号加权、边界与文案格式。"""

import pytest

from app.rag.confidence import compute_evidence_confidence, describe_confidence
from app.rag.retrieval import RetrievedChunk


def _hit(rerank_score, chunk_id=1):
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=0.5,
        rerank_score=rerank_score,
        category="c",
        questions="q",
        answer="a",
        section_path=None,
        content_type=None,
        is_key_clause=False,
    )


def test_empty_hits_all_zero():
    c = compute_evidence_confidence([], threshold=0.5)
    assert (c.score, c.top1, c.effective_count, c.count_score, c.margin) == (
        0.0,
        0.0,
        0,
        0.0,
        0.0,
    )
    assert c.threshold == 0.5


def test_formula_exact_values():
    c = compute_evidence_confidence(
        [_hit(0.8), _hit(0.6, 2), _hit(0.4, 3), _hit(0.2, 4)],
        threshold=0.5,
    )
    assert c.top1 == pytest.approx(0.8)
    assert c.top2 == pytest.approx(0.6)
    assert c.effective_count == 3 and c.count_score == pytest.approx(1.0)
    assert c.margin == pytest.approx(0.25)
    assert c.score == pytest.approx(0.5 * 0.8 + 0.25 * 1.0 + 0.25 * 0.25)


def test_single_hit_margin_is_one():
    c = compute_evidence_confidence([_hit(0.8)], threshold=0.5)
    assert c.margin == 1.0 and c.effective_count == 1
    assert c.score == pytest.approx(0.5 * 0.8 + 0.25 / 3 + 0.25)


def test_zero_top1_or_no_scores_scores_zero():
    assert (
        compute_evidence_confidence(
            [_hit(0.0), _hit(0.0, 2)], threshold=0.1
        ).score
        == 0.0
    )
    assert compute_evidence_confidence([_hit(None)], threshold=0.1).score == 0.0


def test_missing_rerank_scores_are_ignored():
    c = compute_evidence_confidence(
        [_hit(None), _hit(0.6, 2), _hit(None, 3)], threshold=0.5
    )
    assert c.top1 == pytest.approx(0.6)
    assert c.top2 == 0.0
    assert c.margin == 1.0
    assert c.effective_count == 1


def test_describe_confidence_format():
    c = compute_evidence_confidence([_hit(0.8)], threshold=0.9)
    text = describe_confidence(c)
    assert text.startswith("evidence_confidence=") and "< 阈值 0.900" in text
    assert "top1=0.800" in text and "有效证据=1" in text


def test_describe_confidence_uses_ge_when_passing():
    c = compute_evidence_confidence([_hit(0.9)], threshold=0.5)
    assert ">= 阈值 0.500" in describe_confidence(c)


def test_top1_below_epsilon_guard_scores_zero():
    c = compute_evidence_confidence([_hit(1e-12)], threshold=0.5)
    assert c.score == 0.0
    assert c.margin == 0.0
