"""LangGraph 图装配：确定性骨架 + 一个 Agent 节点。

边和条件边就是 spec §4 那张图，没有隐藏路由。`build_graph` 接受依赖与
checkpointer，所以单测能用同一份节点代码 + InMemorySaver 跑全图。
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.deps import AgentDeps
from app.agent.nodes import (
    Nodes,
    after_agent_key,
    gate_key,
    order_key,
    resume_key,
    route_key,
)
from app.agent.state import ChatState
from app.tracing import get_langfuse_handler


def build_graph(deps: AgentDeps, checkpointer) -> CompiledStateGraph:
    """装配并编译。checkpointer 由调用方持有生命周期（lifespan 管关闭）。"""
    nodes = Nodes(deps)

    builder = StateGraph(ChatState)
    builder.add_node("resolve_coreference", nodes.resolve_coreference)
    builder.add_node("classify_intent", nodes.classify_intent)
    builder.add_node("route_by_intent", nodes.route_by_intent)
    builder.add_node("retrieve_knowledge", nodes.retrieve_knowledge)
    builder.add_node("acquire_order", nodes.acquire_order)
    builder.add_node("retrieve_policy", nodes.retrieve_policy)
    builder.add_node("confidence_gate", nodes.confidence_gate)
    builder.add_node("agent", nodes.agent)
    builder.add_node("confirm_ticket", nodes.confirm_ticket)
    builder.add_node("offer_refund", nodes.offer_refund)
    builder.add_node("complaint_reply", nodes.complaint_reply)
    builder.add_node("chitchat_reply", nodes.chitchat_reply)
    builder.add_node("fallback_reply", nodes.fallback_reply)
    builder.add_node("finalize_log", nodes.finalize_log)

    builder.add_edge(START, "resolve_coreference")
    builder.add_conditional_edges(
        "resolve_coreference",
        resume_key,
        {
            "resume": "acquire_order",
            "normal": "classify_intent",
        },
    )
    builder.add_edge("classify_intent", "route_by_intent")

    builder.add_conditional_edges(
        "route_by_intent",
        route_key,
        {
            "knowledge": "retrieve_knowledge",
            "refund": "acquire_order",
            "business": "agent",
            "complaint": "complaint_reply",
            "chitchat": "chitchat_reply",
        },
    )

    builder.add_edge("retrieve_knowledge", "confidence_gate")
    builder.add_conditional_edges(
        "acquire_order",
        order_key,
        {
            "ready": "retrieve_policy",
            "wait": "finalize_log",
        },
    )
    builder.add_edge("retrieve_policy", "confidence_gate")
    builder.add_conditional_edges(
        "confidence_gate",
        gate_key,
        {
            "ok": "agent",
            "weak": "fallback_reply",
            "error": "fallback_reply",
        },
    )

    builder.add_conditional_edges(
        "agent",
        after_agent_key,
        {
            "confirm": "confirm_ticket",
            "refund_form": "offer_refund",
            "finalize": "finalize_log",
        },
    )
    builder.add_edge("confirm_ticket", "agent")
    builder.add_edge("offer_refund", "finalize_log")
    builder.add_edge("complaint_reply", "finalize_log")
    builder.add_edge("chitchat_reply", "finalize_log")
    builder.add_edge("fallback_reply", "finalize_log")
    builder.add_edge("finalize_log", END)

    graph = builder.compile(checkpointer=checkpointer)
    handler = get_langfuse_handler()
    if handler is not None:
        graph = graph.with_config({"callbacks": [handler]})
    return graph
