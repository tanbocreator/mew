"""会话仓储：建会话、改状态（spec §4.2）。

本模块只 import app.models 与 sqlalchemy。

每个函数自带 commit——一个调用就是一个完整短事务。提交责任留在
调用方等于给每个调用点埋一颗丢数据的雷：queue worker、chat 依赖
阶段、工具层都是拿着 session 从不同地方来的，让它们各自惦记
「这次提交了没有」不如在这里一次性兜住。
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Conversation


async def create_conversation(session: AsyncSession, *, user_id: str) -> int:
    """插一条新会话并返回自增 id。

    status 不显式传：模型的 Python 侧默认「进行中」，INSERT 会带上值，
    不依赖测试库里那张 create_all 建的表有没有 DDL 默认值。
    """
    conv = Conversation(user_id=user_id)
    session.add(conv)
    await session.commit()
    return conv.id


async def set_status(session: AsyncSession, conversation_id: int, status: str) -> None:
    """改会话处理状态（如 Task 7 建完工单置「已转人工」）。

    会话不存在时抛 ValueError——那是上游的编程错误（拿着一个没建过的
    conversation_id 来改状态），当场暴露比静默写成「无事发生」强。
    """
    conv = await session.get(Conversation, conversation_id)
    if conv is None:
        raise ValueError(f"会话 {conversation_id} 不存在，无法改状态")
    conv.status = status
    await session.commit()
