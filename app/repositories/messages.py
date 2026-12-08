"""消息仓储：追加、区间读取、首问预览（ch07 spec §13.1）。

tool_calls 列存**原样 OpenAI 线格式**（`function.arguments` 是 JSON 字符串，
不是对象）——读回来 `json.loads(arguments)` 即可还原成
`AIMessage.tool_calls`，所以本模块不做任何转换，原样出入。

ch07 起消息行的自增 id 是层边界/摘要锚点，因此所有读函数都带 `id`；
`append_many` 返回插入 id，供路由把本轮 user 的 id 传给 Agent 排除。

与 conversations.py 同一约定：写函数自带 commit，一个调用一个完整短事务。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Message


@dataclass(frozen=True)
class MessageRow:
    """一条待落库 / 已读回的消息，字段对齐 messages 表。

    frozen：它是从库里读回来的事实，不是可改的工作区——下游
    （rows_to_langchain、queue worker）拿到的应该是确定的值。

    `id`/`created_at` 是 ch07 追加的：层锚点必须能比较数值，侧栏历史
    也要按 id 排序。手搓的待落库行可以不填（默认 None）。
    """

    conversation_id: int
    role: str
    content: str | None
    tool_calls: list[dict] | None
    tool_call_id: str | None
    id: int | None = None
    created_at: datetime | None = None


def _to_row(message: Message) -> MessageRow:
    return MessageRow(
        conversation_id=message.conversation_id,
        role=message.role,
        content=message.content,
        tool_calls=message.tool_calls,
        tool_call_id=message.tool_call_id,
        id=message.id,
        created_at=message.created_at,
    )


async def append_many(
    session: AsyncSession, rows: Sequence[MessageRow]
) -> list[int]:
    """一批消息一次 commit 落库，返回插入行的自增 id（按入参顺序）。

    空列表是合法的 no-op，返回 `[]`。先 `flush` 再 `commit`：SQLite/MySQL
    都要在 flush 后才把自增 id 回填到 ORM 对象上。
    """
    if not rows:
        return []
    objects = [
        Message(
            conversation_id=r.conversation_id,
            role=r.role,
            content=r.content,
            tool_calls=r.tool_calls,
            tool_call_id=r.tool_call_id,
        )
        for r in rows
    ]
    session.add_all(objects)
    await session.flush()
    ids = [message.id for message in objects]
    await session.commit()
    return ids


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
    return [_to_row(m) for m in reversed(list(result))]


async def list_for_conversation(
    session: AsyncSession, conversation_id: int, limit: int
) -> list[MessageRow]:
    """按 id 正序返回该会话最近 limit 条（种子/侧栏历史用）。

    与 `recent` 同口径：SQL 侧取倒数 limit 条再反转，保证长会话只读尾部，
    不会把整张表搬进内存。输出仍是时间正序。
    """
    if limit <= 0:
        return []
    result = await session.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(limit)
    )
    return [_to_row(m) for m in reversed(list(result))]


async def list_after(
    session: AsyncSession,
    conversation_id: int,
    *,
    after_id: int | None,
    before_id: int | None = None,
    limit: int | None = None,
) -> list[MessageRow]:
    """按 id 正序返回 `after_id < id < before_id` 的消息。

    `after_id` 是已摘要锚点（可为 NULL = 从头）；`before_id` 用来把
    本轮刚写的 user 行排除在历史之外；`limit` 限死单次读取量。
    """
    stmt = select(Message).where(Message.conversation_id == conversation_id)
    if after_id is not None:
        stmt = stmt.where(Message.id > after_id)
    if before_id is not None:
        stmt = stmt.where(Message.id < before_id)
    stmt = stmt.order_by(Message.id)
    if limit is not None:
        stmt = stmt.limit(limit)
    result = await session.scalars(stmt)
    return [_to_row(m) for m in result]


async def list_recent_after(
    session: AsyncSession,
    conversation_id: int,
    *,
    after_id: int | None,
    before_id: int | None = None,
    limit: int,
) -> list[MessageRow]:
    """返回 `after_id < id < before_id` 里**最近**的 limit 条（正序）。

    在线上下文只要尾部：`ORDER BY id DESC LIMIT n` 再反转，避免摘要长期
    在飞/失败时把整段未摘要历史读进内存。`limit<=0` 返回空。
    """
    if limit <= 0:
        return []
    stmt = select(Message).where(Message.conversation_id == conversation_id)
    if after_id is not None:
        stmt = stmt.where(Message.id > after_id)
    if before_id is not None:
        stmt = stmt.where(Message.id < before_id)
    result = await session.scalars(
        stmt.order_by(Message.id.desc()).limit(limit)
    )
    return [_to_row(m) for m in reversed(list(result))]


async def first_user_content(
    session: AsyncSession, conversation_id: int
) -> str | None:
    """侧栏首问预览：该会话第一条 `role='user'` 的正文。"""
    return await session.scalar(
        select(Message.content)
        .where(
            Message.conversation_id == conversation_id,
            Message.role == "user",
        )
        .order_by(Message.id)
        .limit(1)
    )
