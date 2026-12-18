"""`query_faq`：混合检索 + 重排 + 证据闸门（spec §11.1）。

流程是固定的：

    question.strip()
      ├ 空 → ToolNotFound（不入池）
      → 改写（fail-open）
      → hybrid_rerank 检索 Top-10
      → 证据闸门
          ├ not_found → 写池 → ToolNotFound
          ├ refused   → 写池 → ToolRefusal
          └ ok        → 编号证据 + 引用快照

三种「不回答」的语义必须分开：没查到（ToolNotFound）、有候选但证据
不足（ToolRefusal）、跑不成（普通异常）。前两者不重试、不落工具轨迹，
故障照写——故障有诊断价值（用户 2026-10-19 的规矩）。

写池是尽力而为：失败只 warning，不改变拒答结果。
"""

from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

from app.config import settings
from app.rag.evidence import build_citations, render_evidence, snapshot_hits
from app.rag.gate import assess_evidence
from app.rag.low_confidence import record_low_confidence
from app.rag.query_understanding import build_query_plan
from app.rag.retrieval import Strategy, retrieve
from app.tools.runner import (
    ToolNotFound,
    ToolRefusal,
    current_conversation_id,
    current_turn_artifacts,
)


def _normalize_category(category: str | None) -> str | None:
    """空串/纯空白视为「没有品类」；真正的转义与过滤在 retrieval 层。"""
    if category is None:
        return None
    value = category.strip()
    return value or None


@tool
async def query_faq(
    question: str,
    category: Annotated[str | None, Field(max_length=255)] = None,
) -> str:
    """检索知识库，回答退换货、配送运费、售后等常见问题。

    传入用户完整原话，不要只挑关键词。用户明确提到品类时可填 category；
    不确定就省略。工具返回带编号的证据，回答时用 [n] 标注依据。

    Args:
        question: 用户的完整问题原文。
        category: 用户明确提到的品类，例如「配送与运费」；不确定就省略。
    """
    question = question.strip()
    if not question:
        raise ToolNotFound("问题是空的，未检索知识库。")

    category = _normalize_category(category)
    plan = await build_query_plan(question)
    hits = await retrieve(
        question,
        strategy=Strategy.HYBRID_RERANK,
        top_k=settings.rag_rerank_top_n,
        category=category,
        plan=plan,
    )
    artifacts = current_turn_artifacts.get()
    if artifacts is not None:
        artifacts.retrieval_snapshot = snapshot_hits(
            hits, settings.low_confidence_snapshot_top_n
        )
    decision = await assess_evidence(question, hits)

    if decision.status == "not_found":
        reason = (
            f"hybrid_rerank 无命中（category={category}）"
            if category
            else "hybrid_rerank 无命中"
        )
        await record_low_confidence(
            raw_question=question,
            source="retrieval_low_conf",
            reason=reason,
            conversation_id=current_conversation_id.get(),
            retrieved_chunks=[],
        )
        raise ToolNotFound(f"知识库里没有找到与「{question}」相关的内容。")

    if decision.status == "refused":
        await record_low_confidence(
            raw_question=question,
            source=decision.source or "self_check",
            reason=decision.reason,
            conversation_id=current_conversation_id.get(),
            retrieved_chunks=snapshot_hits(
                decision.hits, settings.low_confidence_snapshot_top_n
            ),
        )
        raise ToolRefusal(decision.reason or "证据不足，无法给出可靠回答。")

    citations = build_citations(decision.hits)
    artifacts = current_turn_artifacts.get()
    if artifacts is not None:
        artifacts.citations = citations
    return render_evidence(citations)
