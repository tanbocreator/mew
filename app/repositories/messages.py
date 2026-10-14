"""消息仓储：追加、读最近 N 条（spec §4.2、§7.4）。

tool_calls 列存**原样 OpenAI 线格式**的 list（`function.arguments` 是
JSON 字符串，不是对象）——读回来 `json.loads(arguments)` 即可还原成
`AIMessage.tool_calls`，所以本模块不做任何转换，原样出入。

与 conversations.py 同一约定：写函数自带 commit，一个调用一个完整
短事务（理由见该模块 docstring）。
"""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Message


@dataclass(frozen=True)
class MessageRow:
    """一条待落库 / 已读回的消息，字段对齐 messages 表。

    frozen：它是从库里读回来的事实，不是可改的工作区——下游
    （rows_to_langchain、queue worker）拿到的应该是确定的值。
    """

    conversation_id: int
    role: str
    content: str | None
    tool_calls: list[dict] | None
    tool_call_id: str | None


async def append_many(session: AsyncSession, rows: Sequence[MessageRow]) -> None:
    """一批消息一次 commit 落库。空列表是合法的 no-op。"""
    session.add_all(
        Message(
            conversation_id=r.conversation_id,
            role=r.role,
            content=r.content,
            tool_calls=r.tool_calls,
            tool_call_id=r.tool_call_id,
        )
        for r in rows
    )
    await session.commit()


async def recent(
    session: AsyncSession, conversation_id: int, limit: int
) -> list[MessageRow]:
    """按时间正序返回该会话最近 limit 条消息；未知会话返回空表。

    排序键是自增 id 而不是 created_at：一轮里会连插好几条，秒级
    时间戳分不出先后（spec §7.5 同款 ORDER BY id DESC LIMIT n）。
    SQL 侧取倒数 limit 条再 Python 反转，返回时是时间正序。
    """
    result = await session.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(limit)
    )
    return [
        MessageRow(m.conversation_id, m.role, m.content, m.tool_calls, m.tool_call_id)
        for m in reversed(list(result))
    ]
