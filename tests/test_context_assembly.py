"""上下文装配：静态 system、层 2/1、当前 user、合并背景消息（ch07 spec §9）。"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.context.assembly import (
    AgentContext,
    build_agent_context,
    build_dynamic_message,
    build_static_system,
)
from app.prompts.refund import REFUND_ADDENDUM


def h(db_id: int, text: str = "问题") -> HumanMessage:
    return HumanMessage(text, additional_kwargs={"db_id": db_id})


def a(db_id: int, text: str = "回答") -> AIMessage:
    return AIMessage(text, additional_kwargs={"db_id": db_id})


def _ctx(evidence: str):
    return build_agent_context(
        static_system=build_static_system(3),
        history=[],
        current_user=HumanMessage("问题"),
        summary_upto_msg_id=None,
        layer1_from_msg_id=None,
        summary_text="",
        evidence=evidence,
        order=None,
        refund=False,
        assistant_prefix_chars=40,
        model_window=10000,
        max_output_tokens=1000,
    )


def test_static_system_has_no_evidence_or_order():
    system = build_static_system(3)

    assert "本轮知识库检索结果" not in system.content
    assert "本轮订单信息" not in system.content
    assert "你能查订单" in system.content


def test_dynamic_message_is_one_human_message_after_current_user():
    ctx = build_agent_context(
        static_system=SystemMessage("系统"),
        history=[h(1), a(2)],
        current_user=h(3),
        summary_upto_msg_id=None,
        layer1_from_msg_id=None,
        summary_text="第1段：订单 1001",
        evidence="[1] 政策",
        order=None,
        refund=False,
        assistant_prefix_chars=40,
        model_window=10000,
        max_output_tokens=1000,
    )

    assert [m.type for m in ctx.messages] == [
        "system",
        "human",
        "ai",
        "human",
        "human",
    ]
    assert "第1段：订单 1001" in ctx.messages[-1].content
    assert "[1] 政策" in ctx.messages[-1].content
    assert ctx.messages[-1].type == "human"
    assert isinstance(ctx, AgentContext)
    assert ctx.window_count == 5
    assert ctx.hard_trimmed is False


def test_evidence_change_does_not_change_static_system():
    base = build_static_system(3)
    assert _ctx("A").messages[0].content == base.content
    assert _ctx("B").messages[0].content == base.content


def test_no_dynamic_message_when_all_background_empty():
    ctx = build_agent_context(
        static_system=SystemMessage("系统"),
        history=[],
        current_user=HumanMessage("问题"),
        summary_upto_msg_id=None,
        layer1_from_msg_id=None,
        summary_text="",
        evidence=None,
        order=None,
        refund=False,
        assistant_prefix_chars=40,
        model_window=10000,
        max_output_tokens=1000,
    )

    assert [m.type for m in ctx.messages] == ["system", "human"]


def test_layer2_is_shortened_and_layer1_kept_raw():
    ctx = build_agent_context(
        static_system=SystemMessage("系统"),
        history=[h(1), a(2), h(3), a(4, "回答回答"), h(5), a(6, "回答回答")],
        current_user=h(7),
        summary_upto_msg_id=2,
        layer1_from_msg_id=4,
        summary_text="",
        evidence=None,
        order=None,
        refund=False,
        assistant_prefix_chars=2,
        model_window=10000,
        max_output_tokens=1000,
    )

    contents = [m.content for m in ctx.messages]
    assert "回答…" in contents  # 层 2 截短
    assert "回答回答" in contents  # 层 1 原文


def test_order_and_refund_addendum_go_to_dynamic_message():
    order = {
        "order_id": "1001",
        "status": "已签收",
        "product": "耳机",
        "amount": 99,
        "created_at": "2026-12-01",
        "signed_at": "2026-12-03",
        "category": "耳机",
    }

    ctx = build_agent_context(
        static_system=SystemMessage("系统"),
        history=[],
        current_user=HumanMessage("这单能退吗"),
        summary_upto_msg_id=None,
        layer1_from_msg_id=None,
        summary_text="",
        evidence=None,
        order=order,
        refund=True,
        assistant_prefix_chars=40,
        model_window=10000,
        max_output_tokens=1000,
    )

    dynamic = ctx.messages[-1].content
    assert "# 本轮订单信息" in dynamic
    assert "1001" in dynamic
    assert REFUND_ADDENDUM in dynamic
    assert "本轮订单信息" not in ctx.messages[0].content


def test_hard_trim_drops_oldest_layer1_groups_but_keeps_current_user():
    history = []
    for turn in range(5):
        history.extend([h(turn * 2 + 1, "长" * 200), a(turn * 2 + 2, "长" * 200)])
    current = h(99, "当前问题")

    ctx = build_agent_context(
        static_system=build_static_system(3),
        history=history,
        current_user=current,
        summary_upto_msg_id=None,
        layer1_from_msg_id=None,
        summary_text="",
        evidence=None,
        order=None,
        refund=False,
        assistant_prefix_chars=40,
        model_window=2000,
        max_output_tokens=1,
    )

    assert ctx.hard_trimmed is True
    assert ctx.messages[-1] is current
    assert current in ctx.messages
    assert len(ctx.messages) < 1 + len(history) + 1


def test_build_dynamic_message_is_none_when_everything_empty():
    assert (
        build_dynamic_message(
            summary="", evidence=None, order=None, refund=False
        )
        is None
    )
