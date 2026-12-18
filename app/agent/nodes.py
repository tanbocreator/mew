"""ch05 图节点。

本文件只做「读状态、算增量、写状态」；外部世界全部经 `AgentDeps` 进来。
固定出口（投诉/闲聊/弱证据）不 import 模型、不读库，保证零模型调用。

每个节点入口调 `_stage`：同时写 `ch05.node node=...` 日志与 SSE `stage`
事件。验收 1「日志里看到强制检索节点」直接依赖这行日志。
"""

import asyncio
import logging
from dataclasses import asdict

from langchain_core.messages import AIMessage, RemoveMessage, ToolMessage
from langgraph.types import interrupt

from app.agent.deps import AgentDeps, Emit, langgraph_emit
from app.agent.state import (
    ChatState,
    ExitRoute,
    Intent,
    exit_for_intent,
    sanitize_messages,
)
from app.config import settings
from app.prompts.customer_service import REFUSAL_REPLY
from app.prompts.refund import (
    NO_ORDER_REPLY,
    ORDER_SELECT_REPLY,
    REFUND_REASONS,
)
from app.prompts.workflow import (
    CHITCHAT_REPLY,
    COMPLAINT_REPLY,
    RETRIEVAL_ERROR_REPLY,
    complaint_actions,
)
from app.agent.react import _merge_actions, run_react_loop
from app.agent.tool_exec import build_trace_rows, execute_tool
from app.rag.confidence import compute_evidence_confidence, describe_confidence
from app.rag.evidence import build_citations, render_evidence, snapshot_hits
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk
from app.tools import audit
from app.tools.catalog import catalog
from app.tools.order import list_orders_for_user, lookup_order
from app.tools.runner import ToolOutcome, TurnArtifacts
from app.tracing import trace_span, update_trace_metadata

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
        """指代消解 + Query 改写；续跑轮用已选订单补全并跳过意图分类。

        历史不包含本轮 user（最后一条）；`deps.understand_query` 内部只取
        最近 N 条纯文本 Human/AI，ToolMessage 与带 tool_calls 的 AI 会被跳过。
        """
        turn = state.get("turn_id")
        messages = state.get("messages", [])
        history_ctx = state.get("history_ctx", {})
        _, removed = sanitize_messages(messages[:-1])

        selected = (state.get("selected_order_id") or "").strip() or None
        pending_intent = state.get("pending_intent")
        resume = (
            state.get("awaiting_slot") == "order_id"
            and bool(selected)
            and bool(pending_intent)
        )

        cleared = {
            "candidates": [],
            "citations": [],
            "retrieval_snapshot": None,
            "retrieval_error": None,
        }
        if resume:
            # 续跑轮用 pending_query（补全前的问题）+ 已选订单再补全一次；
            # 不重新分类，意图就是等槽位时那个。
            question = state.get("pending_query") or state.get(
                "user_message", ""
            )
            understanding = await self._deps.understand_query(
                question, history_ctx, selected_order_id=selected
            )
            resolved = understanding.resolved_query
            if selected not in resolved:
                resolved = f"{resolved}（订单 {selected}）"
            update: dict = {
                "resolved_query": resolved,
                "query_keywords": understanding.keywords,
                "order_id": selected,
                "needs_order": True,
                "intent": pending_intent,
                "intent_confidence": 1.0,
                "intent_reason": "槽位回填，跳过意图分类",
                "exit_route": ExitRoute.REFUND.value,
                "resume_refund": True,
            }
            update.update(cleared)
            if pending_intent:
                update_trace_metadata(
                    intent=pending_intent, intent_confidence=1.0
                )
            if removed:
                logger.warning(
                    "清理尾部不完整轮次：turn=%s removed=%s", turn, removed
                )
                update["messages"] = [
                    RemoveMessage(id=mid) for mid in removed
                ]
            self._stage(
                "resolve_coreference",
                turn=turn,
                resolved=resolved,
                order_id=selected,
                needs_order=True,
                removed=len(removed),
                resume=True,
            )
            return update

        understanding = await self._deps.understand_query(
            state.get("user_message", ""), history_ctx
        )

        update = {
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
            # ch08：上一轮待确认的写入 / 续跑标记不残留。
            "pending_write": None,
            "agent_continuation": False,
            "resume_decision": None,
            **cleared,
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
            resume=False,
        )
        return update

    async def classify_intent(self, state: ChatState) -> dict:
        """一次结构化调用；任何失败都 fail-open 到「其他」。

        「其他」进 business 出口由 Agent 澄清；不能 fail-open 到「售后」，
        因为售后现在会进退款子流程，分类器挂掉不该把用户推进要订单的子流程。
        """
        turn = state.get("turn_id")
        question = state.get("resolved_query") or state.get("user_message", "")
        history_ctx = state.get("history_ctx", {})

        # 没配小模型时预算只算主调用；配了才把升级重判的预算加上。
        budget = settings.intent_timeout_seconds + (
            settings.intent_escalation_timeout_seconds
            if settings.intent_model
            else 0
        )
        try:
            result = await asyncio.wait_for(
                self._deps.classify_intent(question, history_ctx),
                timeout=budget,
            )
        except Exception as exc:  # noqa: BLE001 - 分类失败必须 fail-open
            logger.warning("意图识别失败，fail-open 到其他：%s", exc)
            update_trace_metadata(intent="其他", intent_confidence=0.0)
            self._stage(
                "classify_intent",
                turn=turn,
                intent="其他",
                confidence=0.0,
                failed=True,
            )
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
        update_trace_metadata(
            intent=intent, intent_confidence=float(result.confidence)
        )
        # stage 放在分类之后：评估按 stage.intent 断言多轮意图，事件必须
        # 带结果，不能只有 node 名。
        self._stage(
            "classify_intent",
            turn=turn,
            intent=intent,
            confidence=float(result.confidence),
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
        # knowledge / refund 都要过闸门；其余出口明确标记被跳过。
        if route not in {ExitRoute.KNOWLEDGE.value, ExitRoute.REFUND.value}:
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
            return {
                "candidates": [],
                "retrieval_error": None,
                "retrieval_snapshot": [],
            }

        plan = QueryPlan(
            canonical=question,
            keywords=list(state.get("query_keywords", []) or []),
        )
        try:
            hits = await asyncio.wait_for(
                self._deps.retrieve(question, plan),
                timeout=settings.rag_tool_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - 检索故障要变成显式 error 档
            logger.exception("知识检索失败：turn=%s", turn)
            return {
                "candidates": [],
                "retrieval_error": f"{type(exc).__name__}: {exc}",
                "retrieval_snapshot": None,
            }

        return {
            "candidates": [asdict(hit) for hit in hits],
            "retrieval_error": None,
            "retrieval_snapshot": snapshot_hits(
                hits, settings.low_confidence_snapshot_top_n
            ),
        }

    async def acquire_order(self, state: ChatState) -> dict:
        """退款子流程第一步：确定订单；缺订单时推选择器并结束本轮。

        订单号优先级：selected_order_id（用户刚点选）> order_id（指代消解
        从原话/历史里 grounding 到的）> 无。缺订单且 `needs_order` 为真时
        推订单卡片；泛政策问题（needs_order=false）直接跳过。
        """
        turn = state.get("turn_id")
        user_id = state.get("user_id", "")
        selected = (state.get("selected_order_id") or "").strip() or None
        understood = (state.get("order_id") or "").strip() or None
        needs_order = bool(state.get("needs_order"))

        if selected:
            valid = {
                item["order_id"]
                for item in list_orders_for_user(
                    user_id, limit=settings.order_picker_limit
                )
            }
            if selected not in valid:
                logger.warning(
                    "槽位回填的订单号 %r 不在用户订单列表里，重新选择",
                    selected,
                )
                selected = None
                # understanding 已被 hint 强制成同一个无效单号，不能再用。
                understood = None

        order_id = selected or understood
        if order_id:
            order = lookup_order(order_id)
            self._stage(
                "acquire_order",
                turn=turn,
                order_id=order_id,
                waiting=False,
            )
            return {
                "refund_order": order,
                "awaiting_slot": None,
                "pending_intent": None,
                "pending_query": None,
            }

        if not needs_order:
            self._stage(
                "acquire_order", turn=turn, order_id=None, waiting=False
            )
            return {"refund_order": None}

        orders = list_orders_for_user(
            user_id, limit=settings.order_picker_limit
        )
        if not orders:
            self._emit({"type": "token", "text": NO_ORDER_REPLY})
            self._emit(
                {
                    "type": "actions",
                    "items": [{"id": "transfer_human", "label": "转人工"}],
                }
            )
            self._stage(
                "acquire_order",
                turn=turn,
                order_id=None,
                waiting=False,
                orders=0,
            )
            return {
                "reply": NO_ORDER_REPLY,
                "messages": [AIMessage(NO_ORDER_REPLY)],
                "refund_order": None,
            }

        intent = state.get("intent")
        question = state.get("resolved_query") or state.get(
            "user_message", ""
        )
        self._emit({"type": "token", "text": ORDER_SELECT_REPLY})
        self._emit(
            {
                "type": "order_select",
                "items": orders,
                "intent": intent,
                "question": question,
            }
        )
        self._stage(
            "acquire_order",
            turn=turn,
            order_id=None,
            waiting=True,
            orders=len(orders),
        )
        return {
            "reply": ORDER_SELECT_REPLY,
            "messages": [AIMessage(ORDER_SELECT_REPLY)],
            "refund_order": None,
            "awaiting_slot": "order_id",
            "pending_intent": intent,
            "pending_query": question,
        }

    async def retrieve_policy(self, state: ChatState) -> dict:
        """退款子流程第二步：扩写 + 多查询强制检索政策；故障显式记 error。"""
        turn = state.get("turn_id")
        question = state.get("resolved_query") or state.get(
            "user_message", ""
        )
        order = state.get("refund_order")

        try:
            queries = await self._deps.expand_queries(question, order)
        except Exception as exc:  # noqa: BLE001 - 扩写失败退回原句
            logger.warning("Query 扩写失败，退回原句：%s", exc)
            queries = [question]

        plan = QueryPlan(
            canonical=question,
            keywords=list(state.get("query_keywords", []) or []),
        )
        self._stage(
            "retrieve_policy",
            turn=turn,
            queries=len(queries),
            order_id=(order or {}).get("order_id"),
        )
        try:
            hits = await asyncio.wait_for(
                self._deps.retrieve_multi(queries, plan),
                timeout=settings.refund_retrieval_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - 检索故障要变成显式 error 档
            logger.exception("退款政策检索失败：turn=%s", turn)
            return {
                "candidates": [],
                "retrieval_error": f"{type(exc).__name__}: {exc}",
                "retrieval_snapshot": None,
            }

        return {
            "candidates": [asdict(hit) for hit in hits],
            "retrieval_error": None,
            "retrieval_snapshot": snapshot_hits(
                hits, settings.low_confidence_snapshot_top_n
            ),
        }

    async def offer_refund(self, state: ChatState) -> dict:
        """退款退货 + 具体订单 + 闸门 ok：推退款表单。

        表单是**申请入口，不是批准**；note 明确写「需人工审核」。售后不自动
        弹——维修/发票问题弹「申请退款」会误导，用户明确要退款时下一轮会
        被判成退款退货。
        """
        turn = state.get("turn_id")
        order = state.get("refund_order") or {}
        order_id = order.get("order_id")
        eligible = (
            state.get("intent") == Intent.REFUND.value
            and bool(order_id)
            and state.get("gate_status") == "ok"
        )
        self._stage(
            "offer_refund",
            turn=turn,
            order_id=order_id,
            offered=eligible,
        )
        if not eligible:
            return {}

        self._emit(
            {
                "type": "refund_form",
                "order_id": order_id,
                "reasons": list(REFUND_REASONS),
                "note": "提交后由人工审核，最终结果以审核为准。",
            }
        )
        return {}

    async def confidence_gate(self, state: ChatState) -> dict:
        """知识类闸门：evidence_confidence 阈值判定；退款子流程照 ch06 规则。

        三档：ok / not_found / refused；检索故障单独 error（不写池）。
        无候选 → not_found；分数 < 阈值 → refused 并写 retrival_low_conf 落池
        （带 Top 召回快照）；≥ 阈值 → ok 交 Agent。退款子流程有政策证据时
        不看分数直接放行（由 Agent 结合订单事实判断）。
        """
        turn = state.get("turn_id")
        question = state.get("resolved_query") or state.get("user_message", "")

        retrieval_error = state.get("retrieval_error")
        if retrieval_error:
            update_trace_metadata(
                gate_status="error", evidence_confidence=None
            )
            self._stage(
                "confidence_gate",
                turn=turn,
                gate="error",
                candidates=0,
                evidence_confidence=None,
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
        order = state.get("refund_order")
        if order and hits:
            # 退款子流程：政策证据已检索到，是否够用来判「这一单能不能退」
            # 交给 Agent（它同时有订单事实），不按知识类阈值拦。
            citations = build_citations(hits)
            evidence = render_evidence(citations)
            payload = _citation_payload(citations)
            if payload:
                self._emit({"type": "citations", "items": payload})
            update_trace_metadata(
                gate_status="ok", evidence_confidence=None
            )
            self._stage(
                "confidence_gate",
                turn=turn,
                gate="ok",
                candidates=len(hits),
                evidence_confidence=None,
            )
            return {
                "gate_status": "ok",
                "gate_reason": "退款子流程：已检索到政策证据，交由 Agent 结合订单事实判断",
                "evidence": evidence,
                "citations": payload,
            }

        if not hits:
            reason = "hybrid_rerank 无命中"
            update_trace_metadata(
                gate_status="not_found", evidence_confidence=None
            )
            await self._deps.record_low_confidence(
                raw_question=question,
                source="retrieval_low_conf",
                reason=reason,
                conversation_id=state.get("conversation_id"),
                retrieved_chunks=[],
            )
            self._stage(
                "confidence_gate",
                turn=turn,
                gate="not_found",
                candidates=0,
                reason=reason,
                evidence_confidence=None,
            )
            return {
                "gate_status": "not_found",
                "gate_reason": reason,
                "evidence": None,
                "citations": [],
            }

        with trace_span(
            "evidence_confidence",
            input=[
                {"chunk_id": hit.chunk_id, "rerank_score": hit.rerank_score}
                for hit in hits
            ],
        ) as span:
            conf = compute_evidence_confidence(hits)
            span.update(
                output={
                    "score": conf.score,
                    "top1": conf.top1,
                    "effective_count": conf.effective_count,
                    "count_score": conf.count_score,
                    "margin": conf.margin,
                    "threshold": conf.threshold,
                }
            )
        degraded = all(hit.rerank_score is None for hit in hits)
        reason = (
            "无精排分（重排降级）：" if degraded else ""
        ) + describe_confidence(conf)
        gate_status = "refused" if conf.score < conf.threshold else "ok"
        update_trace_metadata(
            gate_status=gate_status, evidence_confidence=conf.score
        )
        if conf.score < conf.threshold:
            await self._deps.record_low_confidence(
                raw_question=question,
                source="retrieval_low_conf",
                reason=reason,
                conversation_id=state.get("conversation_id"),
                retrieved_chunks=snapshot_hits(
                    hits, settings.low_confidence_snapshot_top_n
                ),
            )
            self._stage(
                "confidence_gate",
                turn=turn,
                gate="refused",
                candidates=len(hits),
                reason=reason,
                evidence_confidence=conf.score,
            )
            return {
                "gate_status": "refused",
                "gate_reason": reason,
                "evidence": None,
                "citations": [],
            }

        citations = build_citations(hits)
        evidence = render_evidence(citations)
        payload = _citation_payload(citations)
        if payload:
            self._emit({"type": "citations", "items": payload})
        self._stage(
            "confidence_gate",
            turn=turn,
            gate="ok",
            candidates=len(hits),
            reason=reason,
            evidence_confidence=conf.score,
        )
        return {
            "gate_status": "ok",
            "gate_reason": reason,
            "evidence": evidence,
            "citations": payload,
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

    async def confirm_ticket(self, state: ChatState) -> dict:
        """写操作确认节点：interrupt 出预览；resume 后才执行整步。

        interrupt 之前只做纯计算（找写调用、拼预览 payload），resume 时节点
        从头重执行是安全的；所有副作用都在 interrupt 之后。取消时读工具
        照跑、写工具产出 denied outcome 并落「权限拒绝」审计。
        """
        turn = state.get("turn_id")
        pending = state.get("pending_write") or {}
        calls = list(pending.get("calls") or [])
        if not calls:
            return {"pending_write": None}

        write_call = None
        for call in calls:
            spec = catalog.get(call.get("name") or "")
            if spec is not None and spec.permission == "write":
                write_call = call
                break
        if write_call is None:
            # 状态被污染：没有写调用却进了确认节点；清掉 pending 退回 agent。
            return {"pending_write": None, "agent_continuation": True}

        args = write_call.get("args") or {}
        decision = interrupt(
            {
                "type": "ticket_preview",
                "tool_call_id": write_call.get("id"),
                "ticket_type": args.get("ticket_type") or "售后",
                "description": str(args.get("description") or ""),
            }
        )
        intent = state.get("intent")
        if intent:
            update_trace_metadata(
                intent=intent,
                intent_confidence=state.get("intent_confidence"),
            )
        confirmed = (
            isinstance(decision, dict) and decision.get("decision") == "confirm"
        )
        decision_value = (
            decision.get("decision") if isinstance(decision, dict) else None
        )
        conversation_id = state.get("conversation_id")
        artifacts = TurnArtifacts()
        outcomes: list[ToolOutcome] = []
        tool_messages: list[ToolMessage] = []
        actions = list(state.get("actions") or [])
        actions_changed = False

        for call in calls:
            name = call.get("name") or ""
            if name == "suggest_actions":
                outcome = await execute_tool(call, conversation_id, artifacts)
                if outcome.ok:
                    actions = _merge_actions(actions, call.get("args") or {})
                    actions_changed = True
                    self._emit({"type": "actions", "items": actions})
                outcomes.append(outcome)
                tool_messages.append(
                    ToolMessage(outcome.content, tool_call_id=call["id"])
                )
                continue

            spec = catalog.get(name)
            is_write = spec is not None and spec.permission == "write"
            if is_write and not confirmed:
                content = (
                    "用户取消了建单，工单没有创建。"
                    "请告诉用户未创建，不要声称已提交。"
                )
                outcome = ToolOutcome(
                    tool_call_id=call["id"],
                    name=name,
                    ok=False,
                    content=content,
                    elapsed_ms=0,
                    denied=True,
                )
                await audit.record_tool_audit(
                    conversation_id=conversation_id,
                    tool_call_id=call["id"],
                    tool_name=name,
                    source=spec.source if spec is not None else "unknown",
                    arguments=call.get("args") or {},
                    result_summary=None,
                    status=audit.STATUS_PERMISSION,
                    error=content,
                    retries=0,
                    elapsed_ms=0,
                )
                self._emit(
                    {
                        "type": "tool_start",
                        "name": name,
                        "args": call.get("args") or {},
                    }
                )
                self._emit(
                    {
                        "type": "tool_end",
                        "name": name,
                        "ok": False,
                        "not_found": False,
                        "refused": False,
                        "denied": True,
                        "elapsed_ms": 0,
                    }
                )
            else:
                self._emit(
                    {
                        "type": "tool_start",
                        "name": name,
                        "args": call.get("args") or {},
                    }
                )
                outcome = await execute_tool(
                    call,
                    conversation_id,
                    artifacts,
                    allow_write=is_write and confirmed,
                )
                self._emit(
                    {
                        "type": "tool_end",
                        "name": name,
                        "ok": outcome.ok,
                        "not_found": outcome.not_found,
                        "refused": outcome.refused,
                        "denied": outcome.denied,
                        "elapsed_ms": outcome.elapsed_ms,
                    }
                )
            outcomes.append(outcome)
            tool_messages.append(
                ToolMessage(outcome.content, tool_call_id=call["id"])
            )

        if artifacts.citations:
            self._emit(
                {
                    "type": "citations",
                    "items": _citation_payload(artifacts.citations),
                }
            )

        ai_message = AIMessage(
            pending.get("preamble") or "",
            tool_calls=calls,
            id=pending.get("ai_message_id"),
        )
        rows = build_trace_rows(conversation_id, ai_message, outcomes)
        if rows:
            self._emit({"type": "tool_trace", "rows": rows})

        update: dict = {
            "messages": tool_messages,
            "pending_write": None,
            "agent_continuation": True,
            "resume_decision": decision_value,
        }
        if actions_changed:
            update["actions"] = actions
        self._stage(
            "confirm_ticket",
            turn=turn,
            decision=decision_value,
            calls=len(calls),
        )
        return update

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
        # ch07：State 保留完整历史，不再按 HISTORY_READ_LIMIT 瘦身。
        return {"reply": reply}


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
    """条件边：只允许五个合法出口；脏值按业务数据类兜底。"""
    route = state.get("exit_route")
    if route in {item.value for item in ExitRoute}:
        return route
    return ExitRoute.BUSINESS.value


def resume_key(state: ChatState) -> str:
    """条件边：槽位续跑跳过意图分类，直接进取订单节点。"""
    return "resume" if state.get("resume_refund") else "normal"


def order_key(state: ChatState) -> str:
    """条件边：缺订单等待选卡片；有订单 / 泛政策继续检索。"""
    return "wait" if state.get("awaiting_slot") == "order_id" else "ready"


def after_agent_key(state: ChatState) -> str:
    """条件边：待确认写入 → confirm_ticket；退款表单；否则收尾。"""
    if state.get("pending_write"):
        return "confirm"
    if (
        state.get("intent") == Intent.REFUND.value
        and state.get("refund_order")
        and state.get("gate_status") == "ok"
    ):
        return "refund_form"
    return "finalize"


def gate_key(state: ChatState) -> str:
    """条件边：只有 ok 进 Agent；error 与弱证据都去 fallback，但文案不同。"""
    status = state.get("gate_status")
    if status == "ok":
        return "ok"
    if status == "error":
        return "error"
    return "weak"
