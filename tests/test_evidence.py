"""证据首尾排序、编号与渲染。"""

from dataclasses import replace

from app.rag.evidence import (
    Citation,
    build_citations,
    head_tail_order,
    render_evidence,
    snapshot_hits,
)
from app.rag.retrieval import RetrievedChunk


def _chunks(n: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=i,
            score=1.0 - i / 100,
            rerank_score=None,
            category="配送与运费",
            questions=f"问{i}",
            answer=f"答{i}",
            section_path="配送与运费 > 运费标准",
            content_type="policy",
            is_key_clause=False,
        )
        for i in range(n)
    ]


def test_head_tail_order_10():
    assert [c.chunk_id for c in head_tail_order(_chunks(10))] == [
        0, 2, 4, 6, 8, 9, 7, 5, 3, 1
    ]


def test_head_tail_order_5_and_3():
    assert [c.chunk_id for c in head_tail_order(_chunks(5))] == [0, 2, 4, 3, 1]
    assert [c.chunk_id for c in head_tail_order(_chunks(3))] == [0, 2, 1]


def test_head_tail_order_small():
    assert head_tail_order([]) == []
    assert [c.chunk_id for c in head_tail_order(_chunks(1))] == [0]
    assert [c.chunk_id for c in head_tail_order(_chunks(2))] == [0, 1]


def test_build_citations_numbers_by_final_prompt_order():
    citations = build_citations(_chunks(5))

    assert [c.n for c in citations] == [1, 2, 3, 4, 5]
    assert [c.chunk_id for c in citations] == [0, 2, 4, 3, 1]
    assert citations[0].question == "问0"


def test_render_evidence_format():
    text = render_evidence(build_citations(_chunks(3)))

    assert text.startswith("找到 3 条证据（回答时用 [n] 标注依据）：")
    assert "\n[1] 章节：" in text
    assert "\n问：问0" in text
    assert "\n答：答0" in text


def test_render_evidence_omits_missing_section_path():
    chunks = [replace(_chunks(1)[0], section_path=None)]
    text = render_evidence(build_citations(chunks))

    assert "[1]\n问：问0" in text
    assert "章节：" not in text


def test_empty_citations_render_empty():
    assert render_evidence([]) == ""


def test_citation_is_frozen():
    citation = Citation(1, 1, "c", None, "q", "a")
    try:
        citation.n = 2
    except Exception:
        return
    raise AssertionError("Citation 应该是 frozen")


def test_snapshot_hits_fixed_shape_and_limit():
    chunks = [
        RetrievedChunk(
            chunk_id=i,
            score=0.9 - i / 10,
            rerank_score=0.8 - i / 10,
            category="配送与运费",
            questions=f"问{i}",
            answer="长答案" * 100,
            section_path=f"配送与运费 > 节{i}",
            content_type="policy",
            is_key_clause=False,
        )
        for i in range(1, 7)
    ]
    snap = snapshot_hits(chunks, 5)
    assert len(snap) == 5
    assert list(snap[0].keys()) == [
        "chunk_id",
        "section_path",
        "question",
        "answer",
        "score",
        "rerank_score",
    ]
    assert snap[0]["chunk_id"] == 1
    assert snap[0]["section_path"] == "配送与运费 > 节1"
    assert snap[0]["question"] == "问1"
    assert snap[0]["answer"] == "长答案" * 100
    assert snap[4]["chunk_id"] == 5


def test_snapshot_hits_empty():
    assert snapshot_hits([], 5) == []
