"""摘要 Prompt：只验接线与规则关键词，质量留 Task 16 的标注样例。"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.prompts.summary import SUMMARY_SYSTEM_PROMPT, render_summary_transcript


def test_transcript_has_roles_and_tool_marker():
    text = render_summary_transcript(
        [
            HumanMessage("订单 1001 要退款"),
            AIMessage("好的"),
            ToolMessage("工具结果" * 100, tool_call_id="c1"),
        ]
    )

    assert "用户：订单 1001 要退款" in text
    assert "客服：好的" in text
    assert "工具结果：" in text
    assert "旧摘要" not in text


def test_transcript_skips_tool_call_details():
    text = render_summary_transcript(
        [
            HumanMessage("查订单"),
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "query_order",
                        "args": {"order_id": "1001"},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage("已发货", tool_call_id="c1"),
            AIMessage("订单已发货"),
        ]
    )

    assert "query_order" not in text
    assert "用户：查订单" in text and "客服：订单已发货" in text


def test_transcript_truncates_tool_result_to_200_chars():
    text = render_summary_transcript(
        [HumanMessage("问"), ToolMessage("长" * 1000, tool_call_id="c1")]
    )

    assert len(text) < 400


def test_prompt_forbids_invention():
    assert "不许编" in SUMMARY_SYSTEM_PROMPT or "不要编" in SUMMARY_SYSTEM_PROMPT
    assert "订单号" in SUMMARY_SYSTEM_PROMPT
    assert "诉求" in SUMMARY_SYSTEM_PROMPT
    assert "寒暄" in SUMMARY_SYSTEM_PROMPT
