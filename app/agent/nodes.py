"""ch05 图节点。

本文件只做「读状态、算增量、写状态」；外部世界全部经 `AgentDeps` 进来。
固定出口（投诉/闲聊/弱证据）不 import 模型、不读库，保证零模型调用。

每个节点入口调 `_stage`：同时写 `ch05.node node=...` 日志与 SSE `stage`
事件。验收 1「日志里看到强制检索节点」直接依赖这行日志。
"""

import asyncio
import logging
from dataclasses import asdict

from langchain_core.messages import AIMessage, RemoveMessage

from app.agent.deps import AgentDeps, Emit, langgraph_emit
from app.agent.state import (
    ChatState,
    ExitRoute,
    ensure_message_id,
    exit_for_intent,
    sanitize_messages,
)
from app.config import settings
from app.prompts.customer_service import REFUSAL_REPLY
from app.prompts.workflow import (
    CHITCHAT_REPLY,
    COMPLAINT_REPLY,
    RETRIEVAL_ERROR_REPLY,
    complaint_actions,
)
from app.agent.react import run_react_loop
from app.rag.evidence import build_citations, render_evidence
from app.rag.gate import EvidenceDecision
from app.rag.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


class Nodes:
    """九个节点的实现。`emit` 可注入，便于节点单测直接收集事件。"""

    def __init__(self, deps: AgentDeps, emit: Emit | None = None) -> None:
        self._deps = deps
        self._emit = emit or langgraph_emit

    def _stage(self, node: str, **fields) -> None:
        turn = fields.pop("turn", None)
        detail = " ".join(f"{key}={value}" for key, value in fields.items())
        logger.info("ch05.node node=%s turn=%s %s", node, turn, detail)
        self._emit({"type": "stage", "node": node, **fields})

    async def resolve_coreference(self, state: ChatState) -> dict:
        """指代消解 + Query 改写；顺手修掉上一轮中断留下的尾部残轮。

        历史不包含本轮 user（最后一条）；`deps.understand_query` 内部只取
        最近 N 条纯文本 Human/AI，ToolMessage 与带 tool_calls 的 AI 会被跳过。
        """
        turn = state.get("turn_id")
        messages = state.get("messages", [])
        _, removed = sanitize_messages(messages[:-1])

        understanding = await self._deps.understand_query(
            state.get("user_message", ""), messages[:-1]
        )

        update: dict = {
            "resolved_query": understanding.resolved_query,
            "query_keywords": understanding.keywords,
            "order_id": understanding.order_id,
            "needs_order": understanding.needs_order,
            # 订单数据只在当前轮有效；正常轮先清掉上一轮的退款上下文。
            "refund_order": None,
            "resume_refund": False,
            "awaiting_slot": None,
            "pending_intent": None,
            "pending_query": None,
        }
        if removed:
            logger.warning(
                "清理尾部不完整轮次：turn=%s removed=%s", turn, removed
            )
            update["messages"] = [RemoveMessage(id=mid) for mid in removed]

        self._stage(
            "resolve_coreference",
            turn=turn,
            resolved=understanding.resolved_query,
            order_id=understanding.order_id,
            needs_order=understanding.needs_order,
            removed=len(removed),
        )
        return update

    async def classify_intent(self, state: ChatState) -> dict:
        """一次结构化调用；任何失败都 fail-open 到「其他」。

        「其他」进 business 出口由 Agent 澄清；不能 fail-open 到「售后」，
        因为售后现在会进退款子流程，分类器挂掉不该把用户推进要订单的子流程。
        """
        turn = state.get("turn_id")
        question = state.get("resolved_query") or state.get("user_message", "")
        self._stage("classify_intent", turn=turn)

        # 没配小模型时预算只算主调用；配了才把升级重判的预算加上。
        budget = settings.intent_timeout_seconds + (
            settings.intent_escalation_timeout_seconds
            if settings.intent_model
            else 0
        )
        try:
            result = await asyncio.wait_for(
                self._deps.classify_intent(question),
                timeout=budget,
            )
        except Exception as exc:  # noqa: BLE001 - 分类失败必须 fail-open
            logger.warning("意图识别失败，fail-open 到其他：%s", exc)
            return {
                "intent": "其他",
                "intent_confidence": 0.0,
                "intent_reason": "分类失败，fail-open 到其他",
            }

        intent = getattr(result.intent, "value", str(result.intent))
        logger.info(
            "意图识别 turn=%s intent=%s confidence=%.2f",
            turn,
            intent,
            result.confidence,
        )
        return {
            "intent": intent,
            "intent_confidence": float(result.confidence),
            "intent_reason": "",
        }

    async def route_by_intent(self, state: ChatState) -> dict:
        """纯代码查表；非知识类明确标记闸门被跳过。"""
        turn = state.get("turn_id")
        intent = state.get("intent")
        route = exit_for_intent(intent)

        update: dict = {"exit_route": route}
        if route != ExitRoute.KNOWLEDGE.value:
            update["gate_status"] = "skipped"

        self._stage("route_by_intent", turn=turn, intent=intent, exit=route)
        return update

    async def agent(self, state: ChatState) -> dict:
        """主力 Agent：节点内部手写 ReAct 循环。"""
        self._stage("agent", turn=state.get("turn_id"))
        return await run_react_loop(self._deps, state, self._emit)

    async def retrieve_knowledge(self, state: ChatState) -> dict:
        """知识类强制检索；故障与「没命中」分开记。"""
        turn = state.get("turn_id")
        question = state.get("resolved_query") or state.get("user_message", "")
        self._stage("retrieve_knowledge", turn=turn, query_chars=len(question))

        if not question.strip():
            return {"candidates": [], "retrieval_error": None}

        try:
            hits = await asyncio.wait_for(
                self._deps.retrieve(question),
                timeout=settings.rag_tool_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - 检索故障要变成显式 error 档
            logger.exception("知识检索失败：turn=%s", turn)
            return {
                "candidates": [],
                "retrieval_error": f"{type(exc).__name__}: {exc}",
            }

        return {
            "candidates": [asdict(hit) for hit in hits],
            "retrieval_error": None,
        }

    async def confidence_gate(self, state: ChatState) -> dict:
        """三档：ok / not_found / refused；检索故障单独 error。

        自评异常一律 fail-open 放行——裁判挂掉不能把「检索成功」变成拒答。
        """
        turn = state.get("turn_id")
        question = state.get("resolved_query") or state.get("user_message", "")

        retrieval_error = state.get("retrieval_error")
        if retrieval_error:
            self._stage(
                "confidence_gate", turn=turn, gate="error", candidates=0
            )
            return {
                "gate_status": "error",
                "gate_reason": retrieval_error,
                "evidence": None,
                "citations": [],
            }

        hits = [
            RetrievedChunk(**candidate)
            for candidate in state.get("candidates", [])
        ]

        try:
            decision = await self._deps.assess(question, hits)
        except Exception as exc:  # noqa: BLE001 - 自评失败必须 fail-open
            logger.warning("证据闸门异常，fail-open 放行：%s", exc)
            decision = EvidenceDecision(
                status="ok", reason=f"闸门异常，放行：{exc}", hits=hits
            )

        if decision.status == "ok":
            citations = build_citations(decision.hits or hits)
            evidence = render_evidence(citations)
            payload = _citation_payload(citations)
            if payload:
                self._emit({"type": "citations", "items": payload})
            self._stage(
                "confidence_gate",
                turn=turn,
                gate="ok",
                candidates=len(hits),
                reason=decision.reason,
            )
            return {
                "gate_status": "ok",
                "gate_reason": decision.reason,
                "evidence": evidence,
                "citations": payload,
            }

        if decision.status == "not_found":
            source = "retrieval_low_conf"
        else:
            source = decision.source or "self_check"

        await self._deps.record_low_confidence(
            raw_question=question,
            source=source,
            reason=decision.reason,
            conversation_id=state.get("conversation_id"),
        )
        self._stage(
            "confidence_gate",
            turn=turn,
            gate=decision.status,
            candidates=len(hits),
            reason=decision.reason,
        )
        return {
            "gate_status": decision.status,
            "gate_reason": decision.reason,
            "evidence": None,
            "citations": [],
        }

    async def complaint_reply(self, state: ChatState) -> dict:
        self._stage("complaint_reply", turn=state.get("turn_id"))
        return {
            "reply": COMPLAINT_REPLY,
            "messages": [AIMessage(COMPLAINT_REPLY)],
            "actions": complaint_actions(),
        }

    async def chitchat_reply(self, state: ChatState) -> dict:
        self._stage("chitchat_reply", turn=state.get("turn_id"))
        return {
            "reply": CHITCHAT_REPLY,
            "messages": [AIMessage(CHITCHAT_REPLY)],
        }

    async def fallback_reply(self, state: ChatState) -> dict:
        """弱证据与检索故障分开说：前者是「库里没有」，后者是「库挂了」。"""
        status = state.get("gate_status")
        reply = (
            RETRIEVAL_ERROR_REPLY
            if status == "error"
            else REFUSAL_REPLY
        )
        self._stage("fallback_reply", turn=state.get("turn_id"), gate=status)
        return {
            "reply": reply,
            "messages": [AIMessage(reply)],
        }

    async def finalize_log(self, state: ChatState) -> dict:
        """结构化日志 + 按 HISTORY_READ_LIMIT 瘦身检查点。"""
        turn = state.get("turn_id")
        messages = state.get("messages", [])
        reply = state.get("reply")

        if reply is None:
            for message in reversed(messages):
                if isinstance(message, AIMessage) and not message.tool_calls:
                    reply = message.text
                    break

        removes: list[RemoveMessage] = []
        limit = settings.history_read_limit
        if limit > 0 and len(messages) > limit:
            for message in messages[:-limit]:
                removes.append(RemoveMessage(id=ensure_message_id(message)))

        steps = state.get("agent_steps", 0)
        tool_calls = state.get("agent_tool_calls", 0)
        tokens = state.get("approximate_tokens", 0)
        reply_chars = len(reply or "")

        self._stage(
            "finalize_log",
            turn=turn,
            intent=state.get("intent"),
            exit=state.get("exit_route"),
            gate=state.get("gate_status"),
            steps=steps,
            tool_calls=tool_calls,
            tokens=tokens,
            reply_chars=reply_chars,
        )
        logger.info(
            "ch05.turn turn=%s session=%s conversation=%s intent=%s exit=%s "
            "gate=%s steps=%s tool_calls=%s tokens~%s reply_chars=%s",
            turn,
            state.get("session_id"),
            state.get("conversation_id"),
            state.get("intent"),
            state.get("exit_route"),
            state.get("gate_status"),
            steps,
            tool_calls,
            tokens,
            reply_chars,
        )
        return {"messages": removes, "reply": reply}


def _citation_payload(citations) -> list[dict]:
    """Citation → SSE/状态用的纯 dict；检查点不存 dataclass。"""
    return [
        {
            "n": citation.n,
            "chunk_id": citation.chunk_id,
            "category": citation.category,
            "section_path": citation.section_path,
            "question": citation.question,
            "answer": citation.answer,
        }
        for citation in citations
    ]


def route_key(state: ChatState) -> str:
    """条件边：只允许四个合法出口；脏值按业务数据类兜底。"""
    route = state.get("exit_route")
    if route in {item.value for item in ExitRoute}:
        return route
    return ExitRoute.BUSINESS.value


def gate_key(state: ChatState) -> str:
    """条件边：只有 ok 进 Agent；error 与弱证据都去 fallback，但文案不同。"""
    status = state.get("gate_status")
    if status == "ok":
        return "ok"
    if status == "error":
        return "error"
    return "weak"
