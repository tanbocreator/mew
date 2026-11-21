"""图的依赖注入面。

`Nodes` 只认识这里的五个 callable，不认识 `get_chat_model`、不认识 MySQL、
不认识 Ollama。生产由 `default_deps` 装配；单测直接塞假函数——同一张图、
同一份节点代码，只换外部世界。
"""

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from app.prompts.intent import INTENT_SYSTEM_PROMPT, IntentClassification
from app.rag.gate import EvidenceDecision
from app.rag.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

# 节点向 SSE 推事件的唯一出口；测试可注入一个 list.append。
Emit = Callable[[dict], None]


@dataclass(frozen=True)
class AgentDeps:
    """图的外部依赖。字段名同时是测试注入点。"""

    model: BaseChatModel
    classify_intent: Callable[[str], Awaitable[IntentClassification]]
    retrieve: Callable[[str], Awaitable[list[RetrievedChunk]]]
    assess: Callable[
        [str, Sequence[RetrievedChunk]], Awaitable[EvidenceDecision]
    ]
    record_low_confidence: Callable[..., Awaitable[bool]]


def default_classify_intent(
    model: BaseChatModel,
) -> Callable[[str], Awaitable[IntentClassification]]:
    """一次 `with_structured_output` 调用；不流式、不带工具。"""
    structured = model.with_structured_output(
        IntentClassification, method="function_calling"
    )

    async def classify(question: str) -> IntentClassification:
        return await structured.ainvoke(
            [
                SystemMessage(content=INTENT_SYSTEM_PROMPT),
                HumanMessage(content=question),
            ]
        )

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
