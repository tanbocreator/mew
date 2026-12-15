"""model_ctx / history_ctx / 预算日志的固定格式（ch07 spec §12）。"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.context.budget import ContextBudget
from app.context.observability import (
    log_budget,
    log_history_ctx,
    log_model_ctx,
    render_message_block,
)


def _demo_budget() -> ContextBudget:
    return ContextBudget(
        model_window=18000,
        output_reserve=2000,
        user_input_reserve=2000,
        react_peak=3600,
        system_reserve=2640,
        evidence_reserve=1000,
        summary_reserve=400,
        safety_margin=256,
        window_available=6104,
        history_budget=6104,
        layer1_budget=4272,
        layer2_budget=1831,
    )


def test_render_message_block_contains_role_id_and_tool_calls():
    call = {
        "name": "query_order",
        "args": {"order_id": "1001"},
        "id": "c1",
        "type": "tool_call",
    }

    text = render_message_block(
        [AIMessage("", id="a1", tool_calls=[call])]
    )

    assert "role=assistant" in text
    assert "id=a1" in text
    assert "query_order" in text
    assert "tokens~" in text


def test_render_message_block_uses_db_id_and_tool_call_id():
    text = render_message_block(
        [
            HumanMessage("订单", additional_kwargs={"db_id": 101}),
            ToolMessage("已发货", tool_call_id="c1", additional_kwargs={"db_id": 102}),
        ]
    )

    assert "role=user id=101" in text
    assert "role=tool id=102" in text
    assert "tool_call_id=c1" in text


def test_log_history_ctx_contains_summary_and_window(caplog):
    with caplog.at_level("INFO", logger="app.context"):
        log_history_ctx(
            conversation_id=1,
            turn_id="t",
            history_ctx={
                "summary": "第1段：订单 1001 要退款",
                "text": "用户：订单 1001 要退款",
                "count": 1,
                "tokens": 10,
            },
        )

    assert "history_ctx" in caplog.text
    assert "window_count=1" in caplog.text
    assert "summary:" in caplog.text
    assert "第1段：订单 1001 要退款" in caplog.text
    assert "window:" in caplog.text


def test_log_model_ctx_contains_summary_and_window_count(caplog):
    with caplog.at_level("INFO", logger="app.context"):
        log_model_ctx(
            conversation_id=1,
            turn_id="t",
            step=2,
            messages=[HumanMessage("问题")],
            summary="第1段：订单 1001 要退款",
            tokens=10,
        )

    assert "model_ctx" in caplog.text
    assert "step=2" in caplog.text
    assert "第1段：订单 1001 要退款" in caplog.text
    assert "window_count=1" in caplog.text
    assert "messages:" in caplog.text


def test_log_budget_contains_demo_numbers(caplog):
    with caplog.at_level("INFO", logger="app.context"):
        log_budget(_demo_budget())

    assert "context_budget" in caplog.text
    assert "history=6104" in caplog.text
    assert "layer1=4272" in caplog.text
    assert "layer2=1831" in caplog.text
