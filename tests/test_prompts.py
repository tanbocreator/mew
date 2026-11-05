from app.prompts.customer_service import REFUSAL_REPLY, render_system_message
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
    """工具描述本身就是 Prompt（spec §12.1）。

    ch04 起检索是混合的、改写由工具内部做，所以描述必须继续要**完整原话**
    （"不要只挑关键词"），同时给出 `category` 这个预过滤入口、说明返回值
    带 `[n]` 编号。描述里不能再说"语义检索"——那是实现细节，模型只需要
    知道传什么、回来怎么用。
    """
    description = TOOLS_BY_NAME["query_faq"].description
    assert "完整" in description
    assert "不要只挑关键词" in description
    assert "category" in description
    assert "[n]" in description
    assert "语义" not in description


def test_system_prompt_requires_faq_tool_before_clarifying():
    content = render_system_message(brand_name="测试商城", business_scope="服饰").content
    assert "完整原话" in content
    assert "不要先反问" in content


def test_system_prompt_requires_citations_and_refusal():
    """引用与拒答是两条硬边界，缺失时症状是"看起来正常"的幻觉/编造。

    没有引用规则，模型会把证据揉进回答但不给可追溯的编号；没有拒答
    规则，模型遇到证据不足会滑回"我帮您查一下"或拿常识补。
    """
    content = render_system_message(brand_name="测试商城", business_scope="服饰").content
    assert "用同样的编号标注依据" in content
    assert "不许自己编号" in content
    assert "明确拒答" in content
    assert "负面知识清单" in content


def test_refusal_reply_is_exact():
    """拒答文案是固定常量：路由短路与兜底都原样使用，不许模型自由发挥。"""
    assert REFUSAL_REPLY == (
        "抱歉，我在知识库里没有找到足够可靠的依据来回答这个问题。"
        "为了避免给您错误信息，我先不猜测；建议您联系人工客服进一步确认。"
    )
