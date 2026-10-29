"""挖掘输入：最近会话与其中可用的 user/assistant 消息。

口径必须比 `messages.recent()` 松：这里要的是**整段对话**，不是某一轮的
上下文。工具消息一律剔除（挖掘要的是人和客服说的话，不是工具 JSON），
空内容的 assistant（纯工具调用那一行）也剔除——把它喂给模型只会让
extraction 把空串当成一句回答。
"""

import pytest

from app.models import Conversation, Message
from app.repositories.transcripts import load_recent_conversations


@pytest.mark.asyncio
async def test_returns_conversations_desc_and_messages_asc_without_tool(
    sqlite_session,
):
    c1 = Conversation(user_id="u1")
    c2 = Conversation(user_id="u2")
    sqlite_session.add_all([c1, c2])
    await sqlite_session.commit()
    sqlite_session.add_all(
        [
            Message(conversation_id=c2.id, role="user", content="问题二"),
            Message(conversation_id=c1.id, role="user", content="问题一"),
            Message(conversation_id=c1.id, role="tool", content="工具结果"),
            Message(conversation_id=c1.id, role="assistant", content="回答一"),
            Message(conversation_id=c1.id, role="assistant", content=""),
        ]
    )
    await sqlite_session.commit()

    transcripts = await load_recent_conversations(sqlite_session, limit=5)
    assert [t.conversation_id for t in transcripts] == [c2.id, c1.id]
    assert transcripts[0].messages == [("user", "问题二")]
    assert transcripts[1].messages == [("user", "问题一"), ("assistant", "回答一")]


@pytest.mark.asyncio
async def test_limit_is_respected(sqlite_session):
    conversations = [Conversation(user_id=f"u{i}") for i in range(3)]
    sqlite_session.add_all(conversations)
    await sqlite_session.commit()

    transcripts = await load_recent_conversations(sqlite_session, limit=2)
    assert [t.conversation_id for t in transcripts] == [
        conversations[2].id,
        conversations[1].id,
    ]


@pytest.mark.asyncio
async def test_conversation_without_messages_is_returned_empty(sqlite_session):
    empty = Conversation(user_id="u-empty")
    sqlite_session.add(empty)
    await sqlite_session.commit()

    transcripts = await load_recent_conversations(sqlite_session, limit=5)
    assert len(transcripts) == 1
    assert transcripts[0].conversation_id == empty.id
    assert transcripts[0].messages == []  # 是否跳过由挖掘层决定，仓储不越权
