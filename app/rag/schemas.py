"""挖掘阶段的抽取 Schema（spec §8.4）。

和 `app/schemas.py` 同理：`Field(description=...)` **就是 Prompt**，
会进入送给模型的 JSON schema。改描述等于改 Prompt，要重跑真实样本验收。

`source_conversation_id` 允许为 null 而不是必填：模型偶尔会把两段会话
揉成一对，这时硬要求它填一个数字只会逼它猜。留 null，去重阶段照样能
用；真正要防的是「填了本批之外的 id」，那由挖掘层校验。
"""

from pydantic import BaseModel, Field


class QaPair(BaseModel):
    question: str = Field(description="用户问题，改写成不依赖上下文的完整问法")
    answer: str = Field(description="客服回答，保留原意，去掉个人化细节")
    source_conversation_id: int | None = Field(
        default=None, description="来自 [会话 N] 的 N；无法归属填 null"
    )


class QaExtraction(BaseModel):
    pairs: list[QaPair] = Field(
        default_factory=list,
        description="本批会话里可复用的通用问答；没有就返回空数组",
    )
