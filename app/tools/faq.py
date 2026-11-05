"""`query_faq`：查知识库（spec §5.3、§12.1）。

数据源从 `faq` 表的 LIKE 检索换成了 `app.rag.search.search_faq` 的向量
语义检索——签名、返回格式、`ToolNotFound` 语义都保持不变，模型看到的
工具契约一行没改。

**查不到和跑不成是两回事。** 查不到时抛 `ToolNotFound`，`run_tool` 把它翻成
`ok=True, not_found=True` + 一句明说没有的话，而不是 `ok=False`：`ok=False`
会被编排层渲染成"工具执行失败，请如实告诉用户暂时查不到"，而这里该说的是
"我查了，库里确实没有这条"。两者回灌给模型的措辞不同，模型给用户的答复也就不同
——前者像故障，后者是事实。

标 `not_found` 还另有一个用处：编排层**不把这一对工具轨迹落库**
（用户 2026-10-19 的规矩：「查不到就不要写进库里」）。故障照写——
故障是有诊断价值的记录，而"没找到"只是这一轮没问到。

ch04 会把这个薄壳换成「混合检索 + 重排 + 证据自评」的新管线
（`app.rag.retrieval` / `app.rag.gate`）；当前先只摘掉退役的灰色区间判定。
"""

from langchain_core.tools import tool

from app.rag.search import search_faq
from app.tools.runner import ToolNotFound


@tool
async def query_faq(question: str) -> str:
    """检索知识库，回答退换货、配送运费、售后等常见问题。

    传入用户的完整问题原文，不要自己缩短或改写——检索按整句语义匹配，
    换一种说法也能找到。可能返回多条相关内容；没有命中会明确告诉你。

    Args:
        question: 用户的完整问题原文。
    """
    # 只 strip 首尾空白：语义检索吃的是整句，截词、去客套话都会改变
    # 句向量，反而把本来能命中的问题推远。
    question = question.strip()
    hits = await search_faq(question)
    if not hits:
        # 越明确越好（spec §9.3）：告诉模型"库里没有"，它才会老实说不知道。
        # 回一句空列表的话，模型很容易自己拿常识把答案补上。
        raise ToolNotFound(f"知识库里没有找到与「{question}」相关的内容。")

    # 排成给模型读的编号列表，不是 JSON。这条内容**只被模型读**，
    # 没有任何下游代码去解析它（落库也是原样存 text），所以格式该为
    # "读起来省事"服务：JSON 的引号和括号在这里是纯浪费的 token。
    lines = [
        f"{i}. 问：{hit.questions}\n   答：{hit.answer}"
        for i, hit in enumerate(hits, start=1)
    ]
    return f"找到 {len(hits)} 条相关内容：\n" + "\n".join(lines)
