"""FAQ 仓储：关键词检索（spec §6 工具契约）。

query_faq 工具的数据源（Task 7 调它）。本模块只 import app.models
与 sqlalchemy。读函数不 commit——纯读没有可提交的状态，提交责任
只落在写函数上（conversations.py 的既定规矩）。
"""

from typing import NamedTuple

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Faq


class FaqHit(NamedTuple):
    """一条命中的问答对，对齐 faq 表对外可见的三列。

    NamedTuple 而不是 dict：下游（工具层）拿到的字段是确定的，
    少一层「key 打错字要到运行时才炸」的雷。
    """

    question: str
    answer: str
    category: str


async def search_by_keyword(
    session: AsyncSession, keyword: str, limit: int = 3
) -> list[FaqHit]:
    """question / answer 任一列包含关键词即命中，按 id 排序取前 limit 条。

    LIKE 通配符必须转义：用户输入里的 % / _ 是字面量不是通配符，
    不转义的话「满减 20%」会把全表都命中。转义顺序不能反——先转
    反斜杠再转通配符，反了会把刚加上的转义符再转一遍。
    """
    keyword = keyword.strip()
    if not keyword:
        return []  # 空关键词拼出来是 %%，会把全表都命中，宁可空手而归
    escaped = (
        keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    pattern = f"%{escaped}%"
    rows = await session.scalars(
        select(Faq)
        .where(
            or_(
                Faq.question.like(pattern, escape="\\"),
                Faq.answer.like(pattern, escape="\\"),
            )
        )
        .order_by(Faq.id)
        .limit(limit)
    )
    return [
        FaqHit(question=f.question, answer=f.answer, category=f.category)
        for f in rows
    ]


async def list_all(session: AsyncSession) -> list[FaqHit]:
    """全量读出 FAQ，按 id 升序。构建知识库时把它们整体灌进 knowledge_chunks。

    不设 limit：这张表是配置数据（种子 7 条），不是用户聊天记录；
    真要涨到需要分批的量级，再像历史对话那样在 SQL 侧限死。
    """
    rows = await session.scalars(select(Faq).order_by(Faq.id))
    return [
        FaqHit(question=f.question, answer=f.answer, category=f.category)
        for f in rows
    ]
