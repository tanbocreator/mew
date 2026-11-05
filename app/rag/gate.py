"""证据闸门：重排分数下限 + 一次 LLM 自评。

三档结果：

- `not_found`：一条候选都没有；
- `refused`：有候选但证据不足——`source` 区分是重排分过低
  （`retrieval_low_conf`）还是自评说不够（`self_check`），
  调用方据此写低置信度池；
- `ok`：放行到生成阶段。

自评是增强而不是可用性前提：调用异常、超时、解析失败一律
fail-open 放行，避免慢上游把「检索成功」拖成「查不到」。
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import settings
from app.llm import get_chat_model
from app.prompts.rag import SELF_CHECK_SYSTEM_PROMPT
from app.rag.evidence import build_citations, render_evidence
from app.rag.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

FAIL_OPEN_REASON = "自评失败，放行"
REASON_MAX_CHARS = 1000


class EvidenceCheck(BaseModel):
    """自评的结构化输出。字段描述会进入送给模型的 JSON schema。"""

    useful: bool = Field(description="证据是否足以直接回答用户问题")
    reason: str = Field(description="一句话说明为什么够或不够")


@dataclass(frozen=True)
class EvidenceDecision:
    status: str  # ok / not_found / refused
    reason: str | None
    hits: list[RetrievedChunk]
    source: str | None = None  # refused 时：retrieval_low_conf / self_check


def _decision(
    status: str,
    hits: Sequence[RetrievedChunk],
    *,
    reason: str | None = None,
    source: str | None = None,
) -> EvidenceDecision:
    return EvidenceDecision(
        status=status, reason=reason, hits=list(hits), source=source
    )


def _self_check_input(question: str, hits: Sequence[RetrievedChunk]) -> str:
    evidence = render_evidence(build_citations(hits))
    return f"用户问题：{question}\n\n{evidence}"


async def assess_evidence(
    question: str,
    hits: Sequence[RetrievedChunk],
    *,
    model=None,
    timeout: float | None = None,
) -> EvidenceDecision:
    """先看重排分，再决定要不要花一次自评调用。"""
    if not hits:
        return _decision("not_found", [])

    top1 = hits[0].rerank_score
    if top1 is not None and top1 < settings.rag_rerank_min_score:
        reason = (
            f"top1 rerank={top1:.2f} < 阈值 "
            f"{settings.rag_rerank_min_score:.2f}"
        )
        return _decision(
            "refused", hits, reason=reason, source="retrieval_low_conf"
        )

    model = model or get_chat_model()
    wait = (
        timeout
        if timeout is not None
        else settings.rag_self_check_timeout_seconds
    )

    try:
        structured = model.with_structured_output(
            EvidenceCheck, method="function_calling"
        )
        check = await asyncio.wait_for(
            structured.ainvoke(
                [
                    SystemMessage(content=SELF_CHECK_SYSTEM_PROMPT),
                    HumanMessage(content=_self_check_input(question, hits)),
                ]
            ),
            timeout=wait,
        )
        useful = bool(check.useful)
        reason = (check.reason or "").strip()[:REASON_MAX_CHARS]
    except Exception as exc:
        logger.warning("证据自评失败，放行：%s", exc)
        return _decision("ok", hits, reason=FAIL_OPEN_REASON)

    if not useful:
        return _decision("refused", hits, reason=reason, source="self_check")
    return _decision("ok", hits, reason=reason)
