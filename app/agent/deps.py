"""图的依赖注入面。

`Nodes` 只认识这里的 `model` 与七个 callable，不认识 `get_chat_model`、
不认识 MySQL、不认识 Ollama。生产由 `default_deps` 装配；单测直接塞假函数
——同一张图、同一份节点代码，只换外部世界。
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.config import get_stream_writer

from app.agent.tools import agent_tools_for as default_agent_tools_for
from app.agent.understanding import QueryUnderstanding
from app.config import settings
from app.prompts.intent import (
    INTENT_SYSTEM_PROMPT,
    IntentClassification,
    render_intent_input,
)
from app.rag.gate import EvidenceDecision
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

# 节点向 SSE 推事件的唯一出口；测试可注入一个 list.append。
Emit = Callable[[dict], None]


@dataclass(frozen=True)
class AgentDeps:
    """图的外部依赖。字段名同时是测试注入点。"""

    model: BaseChatModel
    understand_query: Callable[..., Awaitable[QueryUnderstanding]]
    classify_intent: Callable[[str, dict], Awaitable[IntentClassification]]
    expand_queries: Callable[
        [str, dict | None], Awaitable[list[str]]
    ]
    retrieve: Callable[[str, QueryPlan], Awaitable[list[RetrievedChunk]]]
    retrieve_multi: Callable[
        [Sequence[str], QueryPlan], Awaitable[list[RetrievedChunk]]
    ]
    assess: Callable[
        [str, Sequence[RetrievedChunk]], Awaitable[EvidenceDecision]
    ]
    record_low_confidence: Callable[..., Awaitable[bool]]
    # ch07：Agent 从 MySQL 读层 2/层 1 历史；None = 没有历史（单测默认）。
    load_history: Callable[..., Awaitable[list[BaseMessage]]] | None = None
    # ch08：按本轮工具快照解析 Agent 可见工具；默认走 catalog + suggest_actions。
    agent_tools_for: Callable[[Sequence[dict] | None], list[BaseTool]] = (
        default_agent_tools_for
    )


def default_classify_intent(
    primary_model: BaseChatModel,
    *,
    escalation_model: BaseChatModel | None = None,
    threshold: float = 0.6,
    primary_timeout: float | None = None,
    escalation_timeout: float | None = None,
) -> Callable[[str], Awaitable[IntentClassification]]:
    """主模型判一次；置信度低于阈值且配了 escalation 时重判一次。

    `escalation_model=None` 表示不走降级路——默认就是这条路，先把准确率
    做上去。升级重判失败/超时保留主结果，不能因为大模型挂了把用户卡住。
    """
    primary = primary_model.with_structured_output(
        IntentClassification, method="function_calling"
    )
    escalation = (
        escalation_model.with_structured_output(
            IntentClassification, method="function_calling"
        )
        if escalation_model is not None
        else None
    )
    primary_wait = (
        primary_timeout
        if primary_timeout is not None
        else settings.intent_timeout_seconds
    )
    escalation_wait = (
        escalation_timeout
        if escalation_timeout is not None
        else settings.intent_escalation_timeout_seconds
    )

    async def classify(
        question: str, history_ctx: dict | None = None
    ) -> IntentClassification:
        request = [
            SystemMessage(content=INTENT_SYSTEM_PROMPT),
            HumanMessage(content=render_intent_input(question, history_ctx)),
        ]
        first = await asyncio.wait_for(
            primary.ainvoke(request), timeout=primary_wait
        )
        if escalation is None or first.confidence >= threshold:
            return first

        logger.info(
            "意图置信度 %.2f 低于 %.2f，升级重判",
            first.confidence,
            threshold,
        )
        try:
            second = await asyncio.wait_for(
                escalation.ainvoke(request), timeout=escalation_wait
            )
        except Exception as exc:  # noqa: BLE001 - 升级失败保留主结果
            logger.warning("意图升级重判失败，保留第一次结果：%s", exc)
            return first
        return second

    return classify


def langgraph_emit(event: dict) -> None:
    """把事件交给 LangGraph 的 custom stream；非图运行环境 no-op。

    节点单测会注入自己的 `emit`，但直接调用节点的诊断代码可能没有图上下文。
    这里吞掉 writer 缺失/写入失败：诊断通道不能反过来把业务打挂。
    """
    try:
        writer = get_stream_writer()
    except Exception:
        return
    try:
        writer(event)
    except Exception:
        logger.debug("custom stream 写入失败，忽略事件 %r", event, exc_info=True)


def default_deps(model: BaseChatModel) -> AgentDeps:
    """生产装配。

    RAG 相关 import 放在函数内：`app.rag.retrieval` 会带出 Milvus / 重排
    客户端，单测只想要 `AgentDeps` 时不该被迫加载它们。
    """
    from app.agent.understanding import resolve_query
    from app.context.budget import effective_rerank_top_k
    from app.db import async_session_factory
    from app.llm import get_chat_model
    from app.memory import rows_to_langchain
    from app.rag.gate import assess_evidence
    from app.rag.low_confidence import record_low_confidence
    from app.rag.query_understanding import build_expanded_queries
    from app.rag.retrieval import (
        Strategy,
        retrieve as rag_retrieve,
        retrieve_multi as rag_retrieve_multi,
    )
    from app.repositories.messages import list_recent_after

    async def understand(
        question: str, history_ctx, *, selected_order_id: str | None = None
    ) -> QueryUnderstanding:
        ctx = history_ctx or {}
        return await resolve_query(
            question,
            history_text=ctx.get("text", ""),
            summary=ctx.get("summary", ""),
            timeout=settings.coreference_timeout_seconds,
            selected_order_id=selected_order_id,
        )

    async def expand_queries(
        question: str, order: dict | None = None
    ) -> list[str]:
        return await build_expanded_queries(
            question,
            order,
            timeout=settings.query_expansion_timeout_seconds,
            max_queries=settings.query_expansion_max_queries,
        )

    async def retrieve(
        question: str, plan: QueryPlan
    ) -> list[RetrievedChunk]:
        return await rag_retrieve(
            question,
            strategy=Strategy.HYBRID_RERANK,
            top_k=effective_rerank_top_k(),
            plan=plan,
        )

    async def retrieve_multi(
        queries: Sequence[str], plan: QueryPlan
    ) -> list[RetrievedChunk]:
        return await rag_retrieve_multi(
            queries,
            plan=plan,
            top_k=effective_rerank_top_k(),
        )

    async def load_history(
        conversation_id: int,
        summary_upto_msg_id: int | None,
        layer1_from_msg_id: int | None,
        before_id: int | None,
    ) -> list[BaseMessage]:
        """从 MySQL 读 `id > summary_upto` 且 `id < before_id` 的消息。

        `layer1_from_msg_id` 不在 SQL 里用：层 1/层 2 的切分交给
        `build_agent_context`，这里只负责把候选历史读全。
        """
        async with async_session_factory() as session:
            rows = await list_recent_after(
                session,
                conversation_id,
                after_id=summary_upto_msg_id,
                before_id=before_id,
                limit=settings.conversation_history_limit,
            )
        return rows_to_langchain(rows)

    async def assess(
        question: str, hits: Sequence[RetrievedChunk]
    ) -> EvidenceDecision:
        return await assess_evidence(question, hits)

    primary = model
    if settings.intent_model:
        primary = get_chat_model(settings.intent_model)
    escalation = None
    if settings.intent_model:
        escalation = get_chat_model(settings.intent_escalation_model or None)

    return AgentDeps(
        model=model,
        understand_query=understand,
        classify_intent=default_classify_intent(
            primary,
            escalation_model=escalation,
            threshold=settings.intent_escalation_threshold,
            primary_timeout=settings.intent_timeout_seconds,
            escalation_timeout=settings.intent_escalation_timeout_seconds,
        ),
        expand_queries=expand_queries,
        retrieve=retrieve,
        retrieve_multi=retrieve_multi,
        assess=assess,
        record_low_confidence=record_low_confidence,
        load_history=load_history,
    )
