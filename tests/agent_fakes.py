"""ch05 图测试的共享假依赖。

只替换外部世界（模型分类、检索、闸门、低置信度池），图与节点本身走生产
代码。`keyword_classifier` 是给集成测试用的确定性路由，不是生产分类器。
"""

from typing import Any, Awaitable, Callable

from langchain_core.messages import AIMessageChunk, BaseMessage

from app.agent.deps import AgentDeps
from app.agent.state import Intent
from app.agent.understanding import QueryUnderstanding
from app.prompts.intent import IntentClassification
from app.rag.gate import EvidenceDecision
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk


async def keyword_classifier(
    question: str, history_ctx: dict | None = None
) -> IntentClassification:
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
        intent = Intent.OTHER
    return IntentClassification(intent=intent, confidence=0.9)


async def _passthrough_understanding(
    question: str, history_ctx, *, selected_order_id: str | None = None
) -> QueryUnderstanding:
    """测试默认：原话透传；有槽位回填时把订单号带进结果。"""
    return QueryUnderstanding(
        question, [], selected_order_id, bool(selected_order_id)
    )


async def _empty_history(*args) -> list:
    """默认没有 MySQL 历史；集成用例会注入读 SQLite 的版本。"""
    return []


async def _single_query(question: str, order=None) -> list[str]:
    return [question] if question.strip() else []


async def _empty_retrieve(
    question: str, plan: QueryPlan
) -> list[RetrievedChunk]:
    return []


async def _empty_retrieve_multi(
    queries, plan: QueryPlan
) -> list[RetrievedChunk]:
    return []


async def _assess_ok(
    question: str, hits: list[RetrievedChunk], *, context=None
) -> EvidenceDecision:
    return EvidenceDecision(status="ok", reason="测试放行", hits=list(hits))


async def _record_ok(**kwargs: Any) -> bool:
    return True


def make_deps(
    *,
    model: Any = None,
    understand_query: Callable[..., Awaitable[QueryUnderstanding]] | None = None,
    classify_intent: Callable[[str, dict], Awaitable[IntentClassification]] | None = None,
    expand_queries: Callable[[str, dict | None], Awaitable[list[str]]] | None = None,
    retrieve: Callable[[str, QueryPlan], Awaitable[list[RetrievedChunk]]] | None = None,
    retrieve_multi: Callable[[object, QueryPlan], Awaitable[list[RetrievedChunk]]] | None = None,
    assess: Callable[[str, list[RetrievedChunk]], Awaitable[EvidenceDecision]] | None = None,
    record_low_confidence: Callable[..., Awaitable[bool]] | None = None,
    load_history: Callable[..., Awaitable[list]] | None = None,
) -> AgentDeps:
    """构造一份可直接传给 `Nodes` / `build_graph` 的依赖。"""

    return AgentDeps(
        model=model,
        understand_query=understand_query or _passthrough_understanding,
        classify_intent=classify_intent or keyword_classifier,
        expand_queries=expand_queries or _single_query,
        retrieve=retrieve or _empty_retrieve,
        retrieve_multi=retrieve_multi or _empty_retrieve_multi,
        assess=assess or _assess_ok,
        record_low_confidence=record_low_confidence or _record_ok,
        load_history=load_history or _empty_history,
    )


class ScriptedChatModel:
    """按脚本逐轮吐 chunk 的假模型；每次 astream 消费一份脚本。

    chunk 必须是真实的 `AIMessageChunk`，工具调用按真上游的分片形状吐：
    第一片带 name/id，后续片 name=None/id=None、args 为字符串碎片。
    """

    def __init__(self, scripts: list[list[AIMessageChunk]]):
        self.scripts = list(scripts)
        self.received: list[list[BaseMessage]] = []
        self.bindings: list[list] = []

    def bind_tools(self, tools, **kwargs):
        self.bindings.append(list(tools))
        return self

    async def astream(self, messages, **kwargs):
        self.received.append(list(messages))
        if not self.scripts:
            raise AssertionError("ScriptedChatModel 没有更多脚本了")
        for chunk in self.scripts.pop(0):
            yield chunk


class AlwaysAnswerModel:
    """永远直接回答的假模型；路由测试只需要一个不会调工具的 Agent。"""

    def __init__(self, text: str = "测试回答"):
        self.text = text
        self.received: list[list[BaseMessage]] = []

    def bind_tools(self, tools, **kwargs):
        return self

    async def astream(self, messages, **kwargs):
        self.received.append(list(messages))
        yield AIMessageChunk(content=self.text)


def text_chunks(text: str) -> list[AIMessageChunk]:
    return [AIMessageChunk(content=text)]


def call_chunks(*calls: tuple[str, str, str], preamble: str = ""):
    """构造一次带工具调用的流式回合。

    calls 是 `(name, args_json, call_id)`；args 按 4 字符切片，保证累加逻辑
    真的被多片驱动，而不是单 chunk 的巧合。
    """

    chunks: list[AIMessageChunk] = []
    if preamble:
        chunks.append(AIMessageChunk(content=preamble))

    for index, (name, args, call_id) in enumerate(calls):
        pieces = [args[i : i + 4] for i in range(0, len(args), 4)] or [""]
        chunks.append(
            AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": name,
                        "args": pieces[0],
                        "id": call_id,
                        "index": index,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        )
        for piece in pieces[1:]:
            chunks.append(
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": None,
                            "args": piece,
                            "id": None,
                            "index": index,
                            "type": "tool_call_chunk",
                        }
                    ],
                )
            )
    return chunks


def invalid_call_chunks(name: str = "query_order", call_id: str = "bad"):
    """参数不是 JSON 对象的非法工具调用（会进 invalid_tool_calls）。"""
    return [
        AIMessageChunk(
            content="",
            tool_call_chunks=[
                {
                    "name": name,
                    "args": "null",
                    "id": call_id,
                    "index": 0,
                    "type": "tool_call_chunk",
                }
            ],
        )
    ]
