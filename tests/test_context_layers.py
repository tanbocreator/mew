"""分层规划、截短与滑窗渲染（ch07 spec §7/§9）。

全部是纯函数：消息用 `additional_kwargs["db_id"]` 模拟 MySQL 行 id，
不碰库、不碰模型。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.context.layers import (
    LayerPlan,
    message_db_id,
    plan_layers,
    render_history_window,
    shorten_layer2,
    split_layers,
    split_turn_groups,
)


def h(db_id: int, text: str = "问题") -> HumanMessage:
    return HumanMessage(text, additional_kwargs={"db_id": db_id})


def a(db_id: int, text: str = "回答") -> AIMessage:
    return AIMessage(text, additional_kwargs={"db_id": db_id})


def a_call(db_id: int, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[
            {
                "name": "query_order",
                "args": {"order_id": "1001"},
                "id": call_id,
                "type": "tool_call",
            }
        ],
        additional_kwargs={"db_id": db_id},
    )


def tool(
    db_id: int, text: str = "工具结果", call_id: str = "call_1"
) -> ToolMessage:
    return ToolMessage(
        text, tool_call_id=call_id, additional_kwargs={"db_id": db_id}
    )


def _plan(messages, **overrides):
    opts = {
        "summary_upto_msg_id": None,
        "layer1_from_msg_id": None,
        "layer1_budget": 1000,
        "layer2_budget": 1000,
        "min_raw_turns": 1,
        "assistant_prefix_chars": 40,
    }
    opts.update(overrides)
    return plan_layers(messages, **opts)


def test_message_db_id_reads_additional_kwargs():
    assert message_db_id(h(7)) == 7
    assert message_db_id(HumanMessage("没有 id")) is None


def test_groups_simple_and_tool_turns():
    groups = split_turn_groups(
        [h(1), a(2), h(3), a_call(4), tool(5), a(6), h(7), a(8)]
    )
    assert [(g.start_id, g.end_id) for g in groups] == [(1, 2), (3, 6), (7, 8)]


def test_groups_skip_leading_orphan_and_incomplete_tail():
    groups = split_turn_groups([tool(1), h(2), a(3), h(4)])
    assert [(g.start_id, g.end_id) for g in groups] == [(2, 3)]


def test_split_layers_by_anchors():
    layer1, layer2 = split_layers(
        [h(1), a(2), h(3), a(4), h(5), a(6)],
        summary_upto_msg_id=2,
        layer1_from_msg_id=4,
    )
    assert [m.additional_kwargs["db_id"] for m in layer2] == [3, 4]
    assert [m.additional_kwargs["db_id"] for m in layer1] == [5, 6]


def test_layer1_demotes_oldest_complete_groups():
    plan = _plan(
        [h(1), a(2), h(3), a(4), h(5), a(6)],
        layer1_budget=2,
        layer2_budget=1000,
    )

    assert isinstance(plan, LayerPlan)
    assert plan.demoted is True
    assert plan.turns_moved == 2
    assert plan.layer1_from_msg_id == 4
    assert [m.additional_kwargs["db_id"] for m in plan.layer1_messages] == [5, 6]
    assert [m.additional_kwargs["db_id"] for m in plan.layer2_raw_messages] == [
        1,
        2,
        3,
        4,
    ]


def test_min_raw_turns_stops_demotion_and_marks_overflow():
    plan = _plan(
        [h(1), a(2), h(3), a(4), h(5), a(6)],
        layer1_budget=1,
        min_raw_turns=2,
    )

    assert plan.turns_moved == 1
    assert plan.layer1_from_msg_id == 2
    assert plan.overflow is True


def test_shorten_rules():
    shortened = shorten_layer2(
        [
            h(1, "用户原话"),
            a(2, "长回答" * 30),
            tool(3, "长工具结果"),
        ],
        assistant_prefix_chars=5,
    )

    assert shortened[0].content == "用户原话"
    assert shortened[1].content.startswith("长回答")
    assert shortened[1].content.endswith("…")
    assert shortened[2].content.startswith("[工具结果已省略")
    assert shortened[2].tool_call_id == "call_1"


def test_shorten_keeps_tool_calls():
    shortened = shorten_layer2(
        [h(1), a_call(2), tool(3), a(4)], assistant_prefix_chars=40
    )

    assert shortened[1].tool_calls[0]["name"] == "query_order"
    assert shortened[2].tool_call_id == "call_1"


def test_trigger_summary_only_when_layer2_over_budget():
    # summary_upto=2、layer1_from=4：层2 是第 3–4 条，层1 是第 5–6 条
    plan = _plan(
        [h(1), a(2), h(3), a(4), h(5), a(6)],
        summary_upto_msg_id=2,
        layer1_from_msg_id=4,
        layer1_budget=1000,
        layer2_budget=1,
    )

    assert plan.trigger_summary is True
    assert (plan.summary_from_msg_id, plan.summary_upto_target) == (3, 4)


def test_layer2_within_budget_does_not_trigger():
    plan = _plan(
        [h(1), a(2), h(3), a(4), h(5), a(6)],
        summary_upto_msg_id=2,
        layer1_from_msg_id=4,
        layer2_budget=1000,
    )

    assert plan.trigger_summary is False


def test_summary_upto_filters_summarized_groups():
    plan = _plan(
        [h(1), a(2), h(3), a(4), h(5), a(6)],
        summary_upto_msg_id=2,
    )

    assert plan.layer2_raw_messages == []
    assert [m.additional_kwargs["db_id"] for m in plan.layer1_messages] == [
        3,
        4,
        5,
        6,
    ]


def test_invalid_anchor_summary_upto_after_layer1_is_empty_layer2():
    plan = _plan(
        [h(1), a(2), h(3), a(4), h(5), a(6)],
        summary_upto_msg_id=4,
        layer1_from_msg_id=2,
    )

    assert plan.layer2_raw_messages == []
    assert plan.layer1_from_msg_id == 4
    assert [m.additional_kwargs["db_id"] for m in plan.layer1_messages] == [5, 6]


def test_layer1_from_missing_id_still_compares_numerically():
    plan = _plan(
        [h(1), a(2), h(3), a(4), h(5), a(6)],
        summary_upto_msg_id=2,
        layer1_from_msg_id=999,
    )

    assert [
        m.additional_kwargs["db_id"] for m in plan.layer2_raw_messages
    ] == [3, 4, 5, 6]
    assert plan.layer1_messages == []


def test_plan_rejects_messages_without_db_id():
    with pytest.raises(ValueError, match="db_id"):
        plan_layers(
            [HumanMessage("问题"), AIMessage("回答")],
            summary_upto_msg_id=None,
            layer1_from_msg_id=None,
            layer1_budget=1000,
            layer2_budget=1000,
            min_raw_turns=1,
            assistant_prefix_chars=40,
        )


def test_render_history_window_skips_tools_and_tool_calls():
    text, count = render_history_window(
        [
            h(1, "问题一"),
            a(2, "回答一"),
            tool(3, "工具里的秘密"),
            a_call(4),
            h(5, "问题二"),
            a(6, "回答二"),
        ],
        limit=2,
    )

    assert count == 2
    assert "问题二" in text and "回答二" in text
    assert "工具里的秘密" not in text
    assert "query_order" not in text
