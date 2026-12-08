"""中文口径的 token 估算（ch07 spec §6.1）。

LangChain 自带的 `count_tokens_approximately` 默认 4 字符/token，是按英文
校准的；中文按这个口径会被严重低估，预算算出来「够用」，实际一发就把
模型窗口撑爆。本模块是 ch07 唯一口径：

- CJK 字符（含中文标点、全角符号）按 1 token/字；
- 其他字符按 4 字符/token；
- 每条消息另加 3 token 协议开销（role、分隔符等）。

估算器和预算常量是一组校准：只改这里的比例、不改
`CONTEXT_SYSTEM_RESERVE_TOKENS` 等常量，净效果会反向。改任何一边都要
重跑 `tests/test_context_budget.py` 的演示数字。
"""

import json
import math
import re
from collections.abc import Sequence

from langchain_core.messages import BaseMessage, ToolMessage

# CJK 统一表意文字（含扩展 A）+ 中文标点 + 全角字符。
_CJK = re.compile(r"[㐀-䶿一-鿿　-〿＀-￯]")

_CJK_PER_CHAR = 1.0
_OTHER_CHARS_PER_TOKEN = 4.0
_MESSAGE_OVERHEAD = 3


def estimate_text_tokens(text: str) -> int:
    """按 CJK 1 token/字、其他 4 字符/token 向上取整。"""
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    other = len(text) - cjk
    return math.ceil(cjk * _CJK_PER_CHAR + other / _OTHER_CHARS_PER_TOKEN)


def _message_payload(message: BaseMessage) -> str:
    """把消息里会发给上游的文本拼成一段，用于估算。

    `AIMessage.tool_calls` 和 `ToolMessage.tool_call_id` 也会进请求体，
    漏掉它们会让带工具的历史被低估。
    """
    parts: list[str] = []
    content = message.content
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(repr(block))
    else:
        parts.append(repr(content))

    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        parts.append(json.dumps(tool_calls, ensure_ascii=False))
    if isinstance(message, ToolMessage) and message.tool_call_id:
        parts.append(message.tool_call_id)
    return "\n".join(parts)


def estimate_message_tokens(message: BaseMessage) -> int:
    """单条消息：内容 + tool_calls/tool_call_id + 3 token 协议开销。"""
    return estimate_text_tokens(_message_payload(message)) + _MESSAGE_OVERHEAD


def estimate_messages_tokens(messages: Sequence[BaseMessage]) -> int:
    """一批消息的总估算。"""
    return sum(estimate_message_tokens(message) for message in messages)


def truncate_to_tokens(text: str, limit: int, marker: str = "…") -> str:
    """截到不超过 `limit` token，末尾保留 `marker`。

    marker 自身的 token 也算进 limit；按 code point 切，不会切出非法
    UTF-8。文本本来就装得下时原样返回，不加 marker。
    """
    if limit <= 0:
        return ""
    if estimate_text_tokens(text) <= limit:
        return text

    marker_tokens = estimate_text_tokens(marker)
    if marker_tokens >= limit:
        # 连 marker 都放不下：最多给 marker 的前缀（按字符粗略切）。
        return marker[: max(0, limit)]

    content_budget = limit - marker_tokens
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_text_tokens(text[:mid]) <= content_budget:
            low = mid
        else:
            high = mid - 1
    return text[:low] + marker
