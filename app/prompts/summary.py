"""后台摘要 Prompt（ch07 spec §8.2）。

这是纯 Prompt 任务：单测只验接线与规则关键词，摘要质量由
`eval/run_ch07_eval.py --case summary-quality` 的标注样例验证。

最重要的不是「写得像摘要」，而是**只提炼事实、绝不补全**：摘要是层 3
唯一的事实来源，一句编出来的订单号会被后续每一轮当成背景。
"""

from collections.abc import Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)

SUMMARY_SYSTEM_PROMPT = """你是客服会话的摘要器。只提炼对话中明确出现的事实与诉求：
- 问过哪款商品 / 型号
- 报过的订单号、手机号等标识
- 用户明确提出的诉求
- 尚未解决的问题

规则：
- 对话里没出现的内容一个字都不许编。
- 寒暄、客套、重复表达全部删掉。
- 用第三人称陈述，长度控制在几十到一两百字。
- 输出只有摘要正文，不要标题、不要解释。"""

_TOOL_PREVIEW_CHARS = 200


def render_summary_transcript(messages: Sequence[BaseMessage]) -> str:
    """把本批层 2 消息渲染成摘要输入。

    只渲染本批，不接收也不拼接旧摘要；工具结果截到 200 字，避免长工具
    输出淹没用户事实。带 tool_calls 的 AI 只取正文（没有正文就跳过）。
    """
    lines: list[str] = []
    turn = 0
    for message in messages:
        if isinstance(message, HumanMessage):
            text = message.text.strip()
            if not text:
                continue
            turn += 1
            lines.append(f"第{turn}轮")
            lines.append(f"用户：{text}")
        elif isinstance(message, AIMessage):
            text = message.text.strip()
            if text:
                lines.append(f"客服：{text}")
        elif isinstance(message, ToolMessage):
            text = message.text.strip()
            if text:
                lines.append(f"工具结果：{text[:_TOOL_PREVIEW_CHARS]}")
    return "\n".join(lines)
