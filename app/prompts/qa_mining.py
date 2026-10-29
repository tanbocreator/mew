"""历史对话挖掘的 System Prompt（spec §8.4）。

这段 Prompt 不是「写得热情」用的，它决定**什么能进知识库**。最贵的错误
不是漏抽，而是把一次性的订单信息抽成通用问答——那条知识以后会被语义检索
命中，客服模型会拿一个别人的订单号去回答新客户。所以规则全部写成否定句：
个人化信息、过程话、工具报错、寒暄，一律跳过。

Prompt 质量不可单测，验证方式是拿真实会话跑 `scripts.mine_qa` 人工抽查
（见 dev-notes）。单测只钉接线：原文进 human 消息、system 里有两条硬规则。
"""

from langchain_core.prompts import ChatPromptTemplate

QA_MINING_SYSTEM_PROMPT = """你是电商客服知识库的质检员。下面给你一批历史客服会话，请从中抽取**可复用的通用问答对**。

规则（按重要性排序）：
1. 只抽「通用、对其他客户也成立」的问答。涉及具体订单号、快递单号、退款单号、手机号、地址、姓名的内容一律跳过。
2. 答案必须在会话原文里有依据，**不许补充会话里没有的信息**，也不许按常识补全。
3. 跳过寒暄、表情、客套话，跳过客服的「稍等」「我帮您查一下」这类过程话，跳过工具报错和「暂时查不到」的答复。
4. 把问题改写成**不依赖上下文的完整问法**（例如「那我的呢」要还原成它真正在问的事），不要保留「这个」「那个」这类指代。
5. 每一对给出 `source_conversation_id`，值必须来自本批 `[会话 N]` 的 N；实在无法归属就填 null，不要编。
6. 如果这批会话里没有可用的通用问答，就返回空 `pairs`——不要为了凑数硬抽。

只输出结构化的结果，不要解释你的抽取过程。"""

TEMPLATE = ChatPromptTemplate.from_messages(
    [("system", QA_MINING_SYSTEM_PROMPT), ("human", "{transcripts}")]
)


def render_qa_mining_messages(transcripts: str) -> list:
    """把一批已渲染成文本的会话交给模型。"""
    return TEMPLATE.format_messages(transcripts=transcripts)
