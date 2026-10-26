from app.prompts.customer_service import render_system_message
from app.prompts.extraction import EXTRACTION_PROMPT
from app.tools import TOOLS_BY_NAME


def test_render_system_message_substitutes_variables():
    msg = render_system_message(brand_name="测试商城", business_scope="服饰")
    assert "测试商城" in msg.content
    assert "服饰" in msg.content
    assert "{" not in msg.content  # 占位符已全部替换


def test_system_message_allows_tools_but_forbids_making_things_up():
    """ch02 的硬边界：能查，但只能依据工具返回的结果说（spec §8）。

    这条**不是**在测 Prompt 写得好不好（那测不了，见模块 docstring），
    测的是 ch01 那套「你不许查」的措辞有没有被清干净。留着它的后果是
    Prompt 明令禁止模型调工具——而模型会照办，工具链整体失效，
    且**没有任何报错**：问订单得到一句"我查不到"，看起来像正常的边界行为。
    """
    content = render_system_message(brand_name="测试商城", business_scope="服饰").content
    assert "工具" in content
    assert "编造" in content
    assert "没有接入订单系统" not in content
    assert "不能查询订单状态" not in content


def test_extraction_prompt_renders_with_text_only():
    msgs = EXTRACTION_PROMPT.format_messages(text="订单 123 要退货")
    assert "订单 123 要退货" in msgs[-1].content


def test_query_faq_description_requests_full_question_and_semantics():
    description = TOOLS_BY_NAME["query_faq"].description
    assert "完整" in description
    assert "语义" in description
    assert "关键词" not in description  # spec §12.1：不要留下关键词检索的暗示


def test_system_prompt_requires_faq_tool_before_clarifying():
    content = render_system_message(brand_name="测试商城", business_scope="服饰").content
    assert "完整原话" in content
    assert "不要先反问" in content
