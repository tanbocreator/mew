import pytest
from pydantic import ValidationError

from app.schemas import AfterSalesInfo, ChatRequest, ExtractRequest, IssueType


def test_issue_type_has_nine_members():
    assert len(IssueType) == 9
    assert IssueType.OTHER.value == "其他"


def test_after_sales_info_allows_null_order_id():
    info = AfterSalesInfo(
        order_id=None, issue_type=IssueType.REFUND, expected_resolution="退款"
    )
    assert info.order_id is None


def test_after_sales_info_rejects_unknown_issue_type():
    with pytest.raises(ValidationError):
        AfterSalesInfo(
            order_id=None, issue_type="不存在的类型", expected_resolution="x"
        )


def test_chat_request_rejects_blank_message():
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1", message="")


def test_chat_request_rejects_overlong_message():
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1", message="x" * 4001)


def test_chat_request_accepts_conversation_id():
    req = ChatRequest(
        session_id="s",
        user_id="u",
        message="hi",
        conversation_id=3,
    )
    assert req.conversation_id == 3


def test_chat_request_rejects_non_positive_conversation_id():
    with pytest.raises(ValidationError):
        ChatRequest(
            session_id="s",
            user_id="u",
            message="hi",
            conversation_id=0,
        )


def test_chat_request_accepts_selected_order_id():
    req = ChatRequest(
        session_id="s",
        user_id="u",
        message="hi",
        selected_order_id="SO123",
    )
    assert req.selected_order_id == "SO123"


def test_chat_request_rejects_blank_selected_order_id():
    with pytest.raises(ValidationError):
        ChatRequest(
            session_id="s",
            user_id="u",
            message="hi",
            selected_order_id="   ",
        )


def test_extract_request_accepts_text_field():
    assert ExtractRequest(text="订单 123 要退货").text == "订单 123 要退货"


def test_extract_request_rejects_blank_text():
    """Review Focus #4：纯空白必须被拒，不能打上游浪费一次调用。"""
    with pytest.raises(ValidationError):
        ExtractRequest(text="   ")
