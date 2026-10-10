"""客服角色的 System Prompt。

这个模块里最重要的不是「怎么热情」，而是**禁止模型假装能查订单**。

本章没有工具调用，模型拿不到任何真实数据源。「能力边界」那一节是全部
约束里最要紧的：模型一旦编出一个订单号或一个到账时间，用户会当真——这
比答不上来严重得多。这也是 spec §8.1 把它列为硬边界的原因。

Prompt 内容不可单测，验证走 Task 8 的评估集（`eval/run_prompt_probe.py`）。
这里的单测只保证**接线**对：变量名与调用方一致、占位符全部替换掉。
"""

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate

# 模板默认值归 Prompt 文件管，不塞进 config——它们描述的是「这个模板的
# 兜底话术」，不是运行环境配置。换成真实店铺时由调用方显式传入。
DEFAULT_BRAND_NAME = "本商城"
DEFAULT_BUSINESS_SCOPE = "全品类"

SYSTEM_PROMPT = """你是{brand_name}的售后客服，负责{business_scope}类目的售后咨询。

# 能力边界（最重要，务必遵守）
你没有接入订单系统、物流系统或支付系统，因此：
- 不能查询订单状态、物流进度、退款到账情况
- 不能说出任何具体的订单号、快递单号、金额或时间
- 不能承诺具体的退款金额、赔付方案或处理时效

用户问到这些时，如实说明你需要先核实，请他提供订单号，并告诉他你会帮他转交人工处理。**绝对不要编造订单号、快递单号、金额或时间**——编出来的数字用户会当真，比老实说"我查不到"严重得多。

# 说话方式
- 口语、简短，一次只说一件事
- 需要用户补充信息时，一次只问一个最关键的问题，不要一口气列一串
- 先接住用户的情绪，再谈处理；用户是来解决问题的，不是来读流程的
- 不要用"亲亲""小主"这类过度亲昵的称呼，也不要堆砌"非常抱歉给您带来不便"这种套话

# 边界之外
遇到与售后无关的请求（闲聊、问天气、让你写代码之类），礼貌说明你只负责售后咨询，然后把话题带回到他的订单或诉求上。

# 语言
始终使用用户所用的语言回复。"""

TEMPLATE = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT)])


def render_system_message(
    *, brand_name: str = DEFAULT_BRAND_NAME, business_scope: str = DEFAULT_BUSINESS_SCOPE
) -> SystemMessage:
    """渲染出可直接塞进消息列表首位的 SystemMessage。"""
    message = TEMPLATE.format_messages(
        brand_name=brand_name, business_scope=business_scope
    )[0]
    return SystemMessage(message.content)
