from app.prompts.customer_service import render_system_message
from app.prompts.extraction import EXTRACTION_PROMPT


def test_render_system_message_substitutes_variables():
    msg = render_system_message(brand_name="测试商城", business_scope="服饰")
    assert "测试商城" in msg.content
    assert "服饰" in msg.content
    assert "{" not in msg.content  # 占位符已全部替换


def test_system_message_forbids_order_lookup():
    """spec §8.1 的硬边界：本章无工具调用，必须禁止模型假装能查订单。"""
    msg = render_system_message(brand_name="测试商城", business_scope="服饰")
    assert "不能" in msg.content or "无权" in msg.content


def test_extraction_prompt_renders_with_text_only():
    msgs = EXTRACTION_PROMPT.format_messages(text="订单 123 要退货")
    assert "订单 123 要退货" in msgs[-1].content
