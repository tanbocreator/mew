"""请求体与提取结果的数据模型。

这里的 `Field(description=...)` 不是写给人看的文档——它会进入送给模型的
JSON schema，是提取准确率的一部分。改描述等于改 Prompt。
"""

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

# 去空白后再校验长度：纯空白串（"   "）必须被拒，
# 否则会白打一次上游、花一次钱，拿回一个空的提取结果。
Message = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]

# 订单卡片回填的订单号：去空白后 1–64 字符；空串是「没选」，不是合法值。
OrderId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
]


class IssueType(str, Enum):
    """售后诉求类型。"""

    # 成员名用英文、值用中文：值才是送给模型和返回给调用方的字面量，
    # 成员名只服务于 Python 侧代码，不应出现中文标识符。
    #
    # 这段理由刻意写成注释而不是 docstring——pydantic 会把 docstring
    # 塞进给模型的 JSON schema，而上面那些话是写给 Python 读者的，
    # 对模型是纯噪声。

    REFUND = "退款"
    RETURN = "退货"
    EXCHANGE = "换货"
    REPAIR = "维修"
    LOGISTICS = "物流"
    QUALITY = "质量问题"
    INVOICE = "发票"
    COMPLAINT = "投诉"
    OTHER = "其他"


class AfterSalesInfo(BaseModel):
    """从一条售后描述里抽出的结构化信息。"""

    order_id: str | None = Field(
        description=(
            "订单号，原样抄录用户给出的字符串。"
            "用户没有提到订单号时填 null——绝对不要编造或推测一个订单号。"
        )
    )
    issue_type: IssueType = Field(
        description=(
            "诉求类型，只能从给定枚举中选一个。"
            "拿不准时选「其他」，不要硬塞进最接近的类别。"
        )
    )
    expected_resolution: str = Field(
        description="用一句话概括用户期望的解决方案，用用户的原话措辞。"
    )


class ChatRequest(BaseModel):
    """POST /api/chat 请求体。"""

    session_id: str = Field(min_length=1, max_length=64)
    # 必填，不给"anonymous"之类的默认值（spec §5.1）：conversations.user_id
    # 是 NOT NULL，兜底默认值会让"页面忘了传"变成查不出来的静默错误——
    # 落库的每一行都写着 anonymous，而没人知道是漏传还是真是匿名用户。
    # 必填的话，漏传当场就是 400。
    user_id: str = Field(min_length=1, max_length=64)
    message: Message
    # 侧栏切回旧会话时显式带上；普通新会话不传，仍走 session 映射。
    conversation_id: int | None = Field(default=None, ge=1)
    # 订单卡片点击时回填；普通消息不带。槽位续跑只认这个字段，不解析文本。
    selected_order_id: OrderId | None = None


class ResumeRequest(BaseModel):
    """POST /api/chat/resume 请求体（ch08 写操作确认流）。"""

    session_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    conversation_id: int | None = Field(default=None, ge=1)
    decision: Literal["confirm", "cancel"]


class FeedbackRequest(BaseModel):
    """POST /api/feedback 请求体（ch09：👎 未解决反馈落池）。"""

    conversation_id: int = Field(ge=1)
    user_id: str = Field(min_length=1, max_length=64)
    turn_id: str = Field(min_length=1, max_length=128)
    rating: Literal["up", "down"]
    question: str = Field(max_length=4000)


class ReviewApproveRequest(BaseModel):
    """POST /api/review/queue/{id}/approve 请求体。"""

    normalized_question: str | None = None
    approved_answer: str


class ExtractRequest(BaseModel):
    """POST /api/extract 请求体。

    字段名是 `text` 而非 `message`：这是待抽取的文本，不是对话消息，
    不参与会话历史。
    """

    text: Message
