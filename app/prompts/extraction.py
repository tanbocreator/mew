"""售后描述的抽取 Prompt。

字段定义在 `app/schemas.py` 的 `AfterSalesInfo`，会被 `with_structured_output`
转成 JSON schema 送给模型——**schema 里已经有字段名和 Field description**。
这里只补 schema 表达不了的那部分：遇到信息缺失时该怎么办。

最关键的一条是订单号：用户没提就必须留空。模型在「帮用户填全信息」的
诱导下编一个格式正确的订单号是很自然的行为，而这个字段的下游是人工
处理队列——一个编出来的单号比一个 null 贵得多。

本 Prompt 的正确性由 Task 8 的评估集验证，此处不写单测断言内容。
"""

from langchain_core.prompts import ChatPromptTemplate

# 注意：不要把 "JSON" 写成占位符或加花括号，ChatPromptTemplate 会把
# 单花括号当变量。需要字面花括号时写两遍（{{ }}），本模板用不到。
EXTRACTION_SYSTEM_PROMPT = """你负责从用户的一段售后描述中抽取结构化信息。

规则：
- 只填 schema 里要求的字段，不要增加字段，不要输出额外的解释文字。
- 订单号必须原样抄录用户在原文中给出的字符串，一个字符都不要改。
- 用户没有提到订单号时，order_id 填 null。**绝对不要编造、补全或猜测订单号**，也不要从"我的订单"这类含糊表述里推断。
- 诉求类型只能从枚举值中选择。同一句话里既有问题又有明确诉求时（如"鞋开胶了，我要退全款"），**以用户明确要求办理的事为准**（退款），而不是问题的性质（质量问题）；只有用户没提出具体诉求时，才按问题性质归类。
- 实在拿不准就选「其他」，不要硬塞进最接近的类别。
- 期望方案用用户自己的措辞概括，不要替换成客服口径的套话，也不要添加用户没有表达过的要求。"""

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", EXTRACTION_SYSTEM_PROMPT),
        ("human", "{text}"),
    ]
)
