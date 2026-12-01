"""ch05 Prompt/固定话术的接线与关键词。

Prompt 的语义正确性不在这里判（那是 `eval.run_prompt_probe` 的活）；
这里钉的是七类意图有没有写全、固定话术有没有被手滑改掉。
"""

from app.prompts.intent import INTENT_SYSTEM_PROMPT
from app.prompts.workflow import (
    AGENT_ADDENDUM,
    AGENT_BUDGET_REPLY,
    CHITCHAT_REPLY,
    COMPLAINT_REPLY,
    EMPTY_REPLY_FAIL,
    EMPTY_REPLY_OK,
    RETRIEVAL_ERROR_REPLY,
)


def test_intent_prompt_lists_all_eight():
    for value in (
        "物流",
        "订单",
        "商品咨询",
        "退款退货",
        "售后",
        "投诉",
        "闲聊",
        "其他",
    ):
        assert value in INTENT_SYSTEM_PROMPT


def test_fixed_replies_are_exact():
    assert CHITCHAT_REPLY == (
        "您好呀，我是客服小猫～我主要负责订单、物流、退换货和售后咨询，"
        "您遇到什么问题可以告诉我。"
    )
    assert COMPLAINT_REPLY == (
        "非常理解您的心情，给您带来不好的体验我很抱歉。您可以选择转接人工客服，"
        "或者让我帮您建一张工单，由售后同事跟进。您点下面的按钮就行。"
    )
    assert "知识库暂时不可用" in RETRIEVAL_ERROR_REPLY
    assert "转人工" in AGENT_BUDGET_REPLY


def test_agent_addendum_mentions_meta_tool():
    assert "suggest_actions" in AGENT_ADDENDUM
    assert "最多 {max_steps} 步" in AGENT_ADDENDUM


def test_empty_replies_are_distinct():
    assert EMPTY_REPLY_OK != EMPTY_REPLY_FAIL
    assert "没有查到" in EMPTY_REPLY_FAIL
