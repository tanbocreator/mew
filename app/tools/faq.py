"""`query_faq`：查常见问题（spec §5.3）。

数据源是 `faq` 表，检索走 `app.repositories.faq.search_by_keyword`。

**查不到和跑不成是两回事。** 查不到时抛 `ToolNotFound`，`run_tool` 把它翻成
`ok=True, not_found=True` + 一句明说没有的话，而不是 `ok=False`：`ok=False`
会被编排层渲染成"工具执行失败，请如实告诉用户暂时查不到"，而这里该说的是
"我查了，库里确实没有这条"。两者回灌给模型的措辞不同，模型给用户的答复也就不同
——前者像故障，后者是事实。

标 `not_found` 还另有一个用处：编排层**不把这一对工具轨迹落库**
（用户 2026-10-19 的规矩：「查不到就不要写进库里」）。故障照写——
故障是有诊断价值的记录，而"没找到"只是这一轮没问到。
"""

from langchain_core.tools import tool

from app.db import async_session_factory
from app.repositories.faq import search_by_keyword
from app.tools.runner import ToolNotFound


@tool
async def query_faq(question: str) -> str:
    """在常见问题库里检索问答对。

    Args:
        question: 检索关键词，取用户问题里的核心词（如「退货政策」「发票」），
            不要带「你们」「请问」这类客套话，也不要整句照抄。
    """
    # 自己开一个短事务，而不是从签名接一个 session：签名就是送给模型的
    # JSON Schema（spec §5.3），多一个形参就多一个模型会去编的东西。
    async with async_session_factory() as session:
        hits = await search_by_keyword(session, question)

    if not hits:
        # 越明确越好（spec §9.3）：告诉模型"库里没有"，它才会老实说不知道。
        # 回一句空列表的话，模型很容易自己拿常识把答案补上。
        raise ToolNotFound(f"常见问题库里没有找到与「{question}」相关的问答。")

    # 排成给模型读的编号列表，不是 JSON。这条内容**只被模型读**，
    # 没有任何下游代码去解析它（落库也是原样存 text），所以格式该为
    # "读起来省事"服务：JSON 的引号和括号在这里是纯浪费的 token。
    lines = [
        f"{i}. 问：{hit.question}\n   答：{hit.answer}"
        for i, hit in enumerate(hits, start=1)
    ]
    return f"找到 {len(hits)} 条相关问答：\n" + "\n".join(lines)
