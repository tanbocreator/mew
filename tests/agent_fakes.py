"""ch05 图测试的共享假依赖。

只替换外部世界（模型分类、检索、闸门、低置信度池），图与节点本身走生产
代码。`keyword_classifier` 是给集成测试用的确定性路由，不是生产分类器。
"""

from typing import Any, Awaitable, Callable

from app.agent.deps import AgentDeps
from app.agent.state import Intent
from app.prompts.intent import IntentClassification
from app.rag.gate import EvidenceDecision
from app.rag.retrieval import RetrievedChunk


async def keyword_classifier(question: str) -> IntentClassification:
    """按关键词判意图；只用于测试，规则与线上 prompt 无关。"""

    if "投诉" in question:
        intent = Intent.COMPLAINT
    elif "退货" in question or "退款" in question:
        intent = Intent.REFUND
    elif "物流" in question:
        intent = Intent.LOGISTICS
    elif "订单" in question:
        intent = Intent.ORDER
    elif "商品" in question or "型号" in question or "规格" in question:
        intent = Intent.PRODUCT
    elif "售后" in question or "维修" in question:
        intent = Intent.AFTER_SALES
    elif "天气" in question or "你好" in question or "闲聊" in question:
        intent = Intent.CHITCHAT
    else:
        intent = Intent.AFTER_SALES
    return IntentClassification(
        intent=intent, confidence=0.9, reason=f"关键词命中「{intent.value}」"
    )


async def _empty_retrieve(question: str) -> list[RetrievedChunk]:
    return []


async def _assess_ok(
    question: str, hits: list[RetrievedChunk]
) -> EvidenceDecision:
    return EvidenceDecision(status="ok", reason="测试放行", hits=list(hits))


async def _record_ok(**kwargs: Any) -> bool:
    return True


def make_deps(
    *,
    model: Any = None,
    classify_intent: Callable[[str], Awaitable[IntentClassification]] | None = None,
    retrieve: Callable[[str], Awaitable[list[RetrievedChunk]]] | None = None,
    assess: Callable[[str, list[RetrievedChunk]], Awaitable[EvidenceDecision]] | None = None,
    record_low_confidence: Callable[..., Awaitable[bool]] | None = None,
) -> AgentDeps:
    """构造一份可直接传给 `Nodes` / `build_graph` 的依赖。"""

    return AgentDeps(
        model=model,
        classify_intent=classify_intent or keyword_classifier,
        retrieve=retrieve or _empty_retrieve,
        assess=assess or _assess_ok,
        record_low_confidence=record_low_confidence or _record_ok,
    )
