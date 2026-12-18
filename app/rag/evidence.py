"""证据排序、编号与渲染。

重排后的候选按分数降序；送给模型时再按「首尾最相关」重排
（`[0,2,4,...,奇数索引降序]`），避免最相关的证据落在长上下文中间
被模型忽略。编号 `[n]` 按最终 prompt 顺序给，所以 `[1]` 永远最相关。

`Citation` 同时是 SSE `citations` 事件的快照：回答开始后再去查库拿
来源，断连或写队列丢弃时就会丢引用；这里在工具返回前就把正文抓稳。
"""

from dataclasses import dataclass
from typing import Sequence

from app.rag.retrieval import RetrievedChunk


@dataclass(frozen=True)
class Citation:
    n: int
    chunk_id: int
    category: str
    section_path: str | None
    question: str
    answer: str


def head_tail_order(hits: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """按 `[0,2,4,...,奇数索引降序]` 重排：头尾都是高相关。"""
    return list(hits[0::2]) + list(reversed(hits[1::2]))


def build_citations(hits: Sequence[RetrievedChunk]) -> list[Citation]:
    """先首尾排序，再按最终顺序编号 1..N。"""
    ordered = head_tail_order(hits)
    return [
        Citation(
            n=index,
            chunk_id=chunk.chunk_id,
            category=chunk.category,
            section_path=chunk.section_path,
            question=chunk.questions,
            answer=chunk.answer,
        )
        for index, chunk in enumerate(ordered, start=1)
    ]


def render_evidence(citations: Sequence[Citation]) -> str:
    """渲染成模型读的证据块；空列表返回空串。"""
    if not citations:
        return ""

    lines = [f"找到 {len(citations)} 条证据（回答时用 [n] 标注依据）："]
    for citation in citations:
        if citation.section_path:
            lines.append(f"[{citation.n}] 章节：{citation.section_path}")
        else:
            lines.append(f"[{citation.n}]")
        lines.append(f"问：{citation.question}")
        lines.append(f"答：{citation.answer}")
    return "\n".join(lines)


def snapshot_hits(
    hits: Sequence[RetrievedChunk], limit: int
) -> list[dict]:
    """落池用的召回片段快照：Top `limit` 条原文 + 得分，原样不截断。

    六个键固定：审核页与后续详情接口都按这个形状读。`answer` 不截断
    ——审核人要拿原文判断「知识库真缺这块」还是「有但没检到」。
    """
    return [
        {
            "chunk_id": hit.chunk_id,
            "section_path": hit.section_path,
            "question": hit.questions,
            "answer": hit.answer,
            "score": hit.score,
            "rerank_score": hit.rerank_score,
        }
        for hit in hits[:limit]
    ]
