"""中文口径的 token 估算与截断（ch07 spec §6.1）。

只测纯函数：不打上游、不碰库。CJK 按 1 token/字，ASCII 按 4 字符/token，
每条消息另加 3 token 协议开销。
"""

from langchain_core.messages import HumanMessage

from app.context.tokens import (
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_text_tokens,
    truncate_to_tokens,
)


def test_cjk_counts_one_token_per_char():
    assert estimate_text_tokens("订单退款") == 4


def test_ascii_four_chars_per_token():
    assert estimate_text_tokens("abcd") == 1


def test_mixed_text_rounds_up():
    assert estimate_text_tokens("订单abcd") == 3  # 2 + 1


def test_message_overhead_is_three():
    assert estimate_message_tokens(HumanMessage("订单")) == 5


def test_messages_tokens_adds_up():
    messages = [HumanMessage("订单"), HumanMessage("abcd")]
    assert estimate_messages_tokens(messages) == 5 + 4


def test_truncate_never_exceeds_limit():
    text = "长" * 100
    assert estimate_text_tokens(truncate_to_tokens(text, 10)) <= 10
    assert truncate_to_tokens(text, 10).endswith("…")


def test_truncate_handles_cjk_and_emoji_boundary():
    text = "中文😀混合" * 20
    cut = truncate_to_tokens(text, 8)
    assert cut.encode("utf-8").decode("utf-8") == cut  # 不切坏 UTF-8
    assert estimate_text_tokens(cut) <= 8


def test_truncate_keeps_short_text_unchanged():
    assert truncate_to_tokens("订单", 10) == "订单"
