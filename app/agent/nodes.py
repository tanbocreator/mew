"""ch05 图节点。

本文件只做「读状态、算增量、写状态」；外部世界全部经 `AgentDeps` 进来。
固定出口（投诉/闲聊/弱证据）不 import 模型、不读库，保证零模型调用。

每个节点入口调 `_stage`：同时写 `ch05.node node=...` 日志与 SSE `stage`
事件。验收 1「日志里看到强制检索节点」直接依赖这行日志。
"""

import asyncio
import logging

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
        """本章原样透传；顺手修掉上一轮中断留下的尾部残轮。"""
        turn = state.get("turn_id")
        messages = state.get("messages", [])
        _, removed = sanitize_messages(messages[:-1])

        update: dict = {"resolved_query": state.get("user_message", "")}
        if removed:
            logger.warning(
                "清理尾部不完整轮次：turn=%s removed=%s", turn, removed
            )
            update["messages"] = [RemoveMessage(id=mid) for mid in removed]

        self._stage("resolve_coreference", turn=turn, removed=len(removed))
        return update

    async def classify_intent(self, state: ChatState) -> dict:
        """一次结构化调用；任何失败都 fail-open 到售后。"""
        turn = state.get("turn_id")
        question = state.get("user_message", "")
        self._stage("classify_intent", turn=turn)

        try:
            result = await asyncio.wait_for(
                self._deps.classify_intent(question),
                timeout=settings.intent_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - 分类失败必须 fail-open
            logger.warning("意图识别失败，fail-open 到售后：%s", exc)
            return {
                "intent": "售后",
                "intent_confidence": 0.0,
                "intent_reason": f"分类失败，fail-open 到业务数据类：{exc}",
            }

        intent = getattr(result.intent, "value", str(result.intent))
        logger.info(
            "意图识别 turn=%s intent=%s confidence=%.2f reason=%s",
            turn,
            intent,
            result.confidence,
            result.reason,
        )
        return {
            "intent": intent,
            "intent_confidence": float(result.confidence),
            "intent_reason": result.reason,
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


def route_key(state: ChatState) -> str:
    """条件边：只允许四个合法出口；脏值按业务数据类兜底。"""
    route = state.get("exit_route")
    if route in {item.value for item in ExitRoute}:
        return route
    return ExitRoute.BUSINESS.value
