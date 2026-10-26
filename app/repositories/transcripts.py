"""挖掘输入：按会话 id 降序取最近若干段完整对话。

和 `messages.recent()` 的区别：那边服务「本轮上下文」，只要最近几条；
这里服务「挖掘」，要的是整段会话。因此：
- 工具消息一律剔除（挖掘要人和客服说的话，不是工具 JSON）；
- 空的 assistant（纯工具调用那一行）也剔除，喂给模型只会被当成一句空回答；
- 消息按 id 升序（不是时间戳——同一秒内几条消息分不出先后）；
- 不足两轮的会话也返回，由挖掘层决定跳过并计数，仓储不越权。
"""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Conversation, Message


@dataclass(frozen=True)
class Transcript:
    conversation_id: int
    messages: list[tuple[str, str]]


async def load_recent_conversations(
    session: AsyncSession, *, limit: int
) -> list[Transcript]:
    ids = list(
        await session.scalars(
            select(Conversation.id).order_by(Conversation.id.desc()).limit(limit)
        )
    )
    if not ids:
        return []

    rows = list(
        await session.scalars(
            select(Message)
            .where(
                Message.conversation_id.in_(ids),
                Message.role.in_(("user", "assistant")),
                Message.content.is_not(None),
                Message.content != "",
            )
            .order_by(Message.id)
        )
    )

    grouped: dict[int, list[tuple[str, str]]] = {cid: [] for cid in ids}
    for message in rows:
        grouped[message.conversation_id].append((message.role, message.content))
    return [Transcript(cid, grouped[cid]) for cid in ids]
