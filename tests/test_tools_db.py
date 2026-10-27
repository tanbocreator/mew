"""工具层：`query_faq` 的检索语义与 `create_ticket` 的真查库。

检索语义（阈值、去重、索引失配）已经在 `test_rag_search.py` 里钉过了，
这里**不重复测检索**——`query_faq` 只是个薄壳，测它把结果读成模型能用的
样子、把"没查到"和"跑失败"分开。剩下的重点是工单：

1. **查不到 ≠ 失败**。`ok=False` 的意思是"工具没跑成"，不是"没查到"。
   查不到是 `ok=True, not_found=True` + 一句明说没有的话，这个区别决定了
   回灌给模型的语气，也决定编排层落不落这一对轨迹（没找到不落，故障照写）。
2. **`create_ticket` 从 contextvar 拿会话**（spec §6.5），签名里不许有它。
3. **`ticket_type` 是三个值不是九个**（spec §5.3）——复用了 ch01 的
   `IssueType` 就是数据库层的 `DataError`。
"""

import pytest
from sqlalchemy import select

from app.models import Conversation, Ticket
from app.rag.embedding import EmbeddingError
from app.rag.search import KnowledgeHit
from app.repositories.conversations import create_conversation
from app.tools import ALL_TOOLS, TOOLS_BY_NAME
from app.tools.runner import current_conversation_id, run_tool, set_current_conversation
from app.tools.ticket import create_ticket


def _call(name: str, args: dict, call_id: str = "call_1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.fixture
def db_tools(sqlite_session_factory, monkeypatch):
    """把 `create_ticket` 自己开的事务指到 SQLite 上。

    `query_faq` 不再直接查库（检索走 `app.rag.search`，由
    `test_rag_search.py` 用假 embedder/store 覆盖），所以这里只剩工单。
    打在**工具模块**上而不是 `app.db` 上：工具用的是
    `from app.db import async_session_factory`，名字在建模块时就绑好了，
    改 `app.db` 里那个改名不影响已导入的引用。同一个坑 ch01 的
    `test_lifespan.py` 也踩过一次。
    """
    monkeypatch.setattr("app.tools.ticket.async_session_factory", sqlite_session_factory)
    return sqlite_session_factory


async def _conversation_status(factory, conversation_id: int) -> str:
    async with factory() as session:
        conv = await session.get(Conversation, conversation_id)
        assert conv is not None
        return conv.status


async def _ticket_count(factory) -> int:
    async with factory() as session:
        return len((await session.scalars(select(Ticket))).all())


def test_registry_has_five_tools() -> None:
    """注册表就是模型能看到的全部工具（spec §6.1）。

    数一遍不是形式主义：漏绑一个工具的症状是"模型偶尔不调它"，
    看起来像运气问题，而根因在一行 import 上。
    """
    assert {t.name for t in ALL_TOOLS} == {
        "query_order",
        "query_product",
        "query_logistics",
        "query_faq",
        "create_ticket",
    }
    assert set(TOOLS_BY_NAME) == {t.name for t in ALL_TOOLS}


class TestQueryFaq:
    @pytest.mark.asyncio
    async def test_hit_is_formatted_numbered_list(self, monkeypatch) -> None:
        """命中后要排成模型好读的编号列表，而不是把 dataclass 直接扔回去。"""
        hit = KnowledgeHit(
            chunk_id=1,
            score=0.9,
            category="配送与运费",
            questions="运费标准",
            answer="满 99 元免运费，不满收 10 元。",
            section_path="配送与运费 > 运费标准",
            content_type="policy",
            is_key_clause=False,
        )

        async def fake_search(question):
            return [hit]

        monkeypatch.setattr("app.tools.faq.search_faq", fake_search)

        out = await run_tool(
            TOOLS_BY_NAME["query_faq"], _call("query_faq", {"question": "邮费是多少"})
        )
        assert out.ok is True
        assert out.not_found is False
        assert "找到 1 条相关内容" in out.content
        assert "问：运费标准" in out.content
        assert "答：满 99 元免运费" in out.content

    @pytest.mark.asyncio
    async def test_empty_result_is_not_found_not_failure(self, monkeypatch) -> None:
        """没召回命中不是失败：`ok=True, not_found=True`，语气是"查了没有"。"""

        async def fake_search(question):
            return []

        monkeypatch.setattr("app.tools.faq.search_faq", fake_search)

        out = await run_tool(
            TOOLS_BY_NAME["query_faq"], _call("query_faq", {"question": "邮费是多少"})
        )
        assert out.ok is True
        assert out.not_found is True
        assert "知识库里没有找到" in out.content

    @pytest.mark.asyncio
    async def test_grey_zone_rejection_becomes_not_found(self, monkeypatch) -> None:
        """dense 返回了灰色区间命中，但相关性判定全拒 → 仍是「查了没有」。

        判定放在工具内部，所以 `not_found` 的语义不变；这里只钉住接线，
        判定逻辑本身由 `test_rag_relevance.py` 覆盖。
        """
        hit = KnowledgeHit(
            chunk_id=1,
            score=0.67,
            category="配送与运费",
            questions="配送范围",
            answer="全国大部分地区可送达。",
            section_path=None,
            content_type="policy",
            is_key_clause=False,
        )
        seen = []

        async def fake_search(question):
            return [hit]

        async def fake_filter(question, hits):
            seen.append((question, hits))
            return []

        monkeypatch.setattr("app.tools.faq.search_faq", fake_search)
        monkeypatch.setattr("app.tools.faq.filter_relevant", fake_filter)

        out = await run_tool(
            TOOLS_BY_NAME["query_faq"],
            _call("query_faq", {"question": "  支持货到付款吗  "}),
        )
        assert out.ok is True
        assert out.not_found is True
        assert "知识库里没有找到" in out.content
        assert seen == [("支持货到付款吗", [hit])]

    @pytest.mark.asyncio
    async def test_question_is_passed_verbatim(self, monkeypatch) -> None:
        """语义检索吃整句：工具只 strip 首尾空白，不截词、不改写。"""
        seen = []

        async def fake_search(question):
            seen.append(question)
            return []

        monkeypatch.setattr("app.tools.faq.search_faq", fake_search)

        await run_tool(
            TOOLS_BY_NAME["query_faq"],
            _call("query_faq", {"question": "  邮费是多少  "}),
        )
        assert seen == ["邮费是多少"]  # tool 负责 strip，语义检索收整句

    @pytest.mark.asyncio
    @pytest.mark.parametrize("exc", [EmbeddingError("x"), RuntimeError("x")])
    async def test_retrieval_failure_is_failure_not_not_found(
        self, monkeypatch, exc
    ) -> None:
        """嵌入挂了、Milvus 挂了都是**跑不成**，要按故障回灌给模型。"""

        async def fake_search(question):
            raise exc

        monkeypatch.setattr("app.tools.faq.search_faq", fake_search)

        out = await run_tool(
            TOOLS_BY_NAME["query_faq"], _call("query_faq", {"question": "邮费是多少"})
        )
        assert out.ok is False
        assert out.not_found is False
        assert "执行出错" in out.content
        assert "不要凭常识推测" in out.content


def test_query_faq_signature_still_only_question() -> None:
    assert (
        set(TOOLS_BY_NAME["query_faq"].args_schema.model_json_schema()["properties"])
        == {"question"}
    )


class TestCreateTicket:
    @pytest.mark.asyncio
    async def test_uses_conversation_from_contextvar(
        self, db_tools, sqlite_session_factory
    ) -> None:
        """spec §6.5：会话 id 走 contextvar，不走形参。

        形参里一旦有了 `conversation_id`，它就会出现在 JSON Schema 里，
        模型会开始给它编值——编出来的数字照样能过校验，然后工单挂到别人
        会话上。所以这条同时断言**签名里没有它**。
        """
        async with sqlite_session_factory() as s:
            conversation_id = await create_conversation(s, user_id="u-ticket")

        token = set_current_conversation(conversation_id)
        try:
            out = await run_tool(
                create_ticket,
                _call(
                    "create_ticket",
                    {"description": "快递三天没动", "ticket_type": "投诉"},
                ),
            )
        finally:
            current_conversation_id.reset(token)

        assert out.ok is True
        assert "T" in out.content
        assert (
            set(create_ticket.args_schema.model_json_schema()["properties"])
            == {"description", "ticket_type"}
        )
        async with sqlite_session_factory() as s:
            ticket = (await s.scalars(select(Ticket))).one()
        assert ticket.conversation_id == conversation_id
        assert ticket.description == "快递三天没动"

    @pytest.mark.asyncio
    async def test_marks_conversation_handoff(
        self, db_tools, sqlite_session_factory
    ) -> None:
        """建完工单要把会话置「已转人工」（spec §5.3）。

        这一步最容易漏，而漏了**没有任何地方会报错**：工单建出来了、
        用户也收到回复了，只是后台队列里那张"已转人工"的筛子筛不到它——
        这单就一直没人接。所以必须有一条测试盯着。
        """
        async with sqlite_session_factory() as s:
            conversation_id = await create_conversation(s, user_id="u-handoff")
        assert await _conversation_status(sqlite_session_factory, conversation_id) == "进行中"

        token = set_current_conversation(conversation_id)
        try:
            out = await run_tool(
                create_ticket,
                _call(
                    "create_ticket",
                    {"description": "收到的是空盒子", "ticket_type": "售后"},
                ),
            )
        finally:
            current_conversation_id.reset(token)

        assert out.ok is True
        assert (
            await _conversation_status(sqlite_session_factory, conversation_id)
            == "已转人工"
        )

    @pytest.mark.asyncio
    async def test_without_conversation_context_fails_loudly(
        self, db_tools, sqlite_session_factory
    ) -> None:
        """路由忘了 set contextvar 是**装配错误**，不能静默建一张孤儿工单。

        `conversation_id` 是 NOT NULL 且有外键，拿 None 去插在 MySQL 上会
        当场炸——但那是在真库上、且报错信息指向 SQL 而不是指向"你忘了设
        contextvar"。所以在工具里主动拦一道，把话说清楚。
        """
        async with sqlite_session_factory() as s:
            await create_conversation(s, user_id="u-orphan")

        assert current_conversation_id.get() is None  # 前置：确实没设
        out = await run_tool(
            create_ticket,
            _call("create_ticket", {"description": "无主工单", "ticket_type": "咨询"}),
        )

        assert out.ok is False
        assert await _ticket_count(sqlite_session_factory) == 0


def test_ticket_type_is_limited_to_the_three_enum_values() -> None:
    """`Literal` 三值，不是 ch01 的九值 `IssueType`（spec §5.3）。

    这个 Literal 会变成 JSON Schema 里的 enum，所以它**同时是 Prompt**：
    模型只会在三个值里挑。而 `tickets.ticket_type` 的 ENUM 也只有三个，
    传「物流」进去是数据库层的 DataError——在真库上才炸，单测看不见。
    """
    properties = create_ticket.args_schema.model_json_schema()["properties"]
    assert properties["ticket_type"]["enum"] == ["售后", "投诉", "咨询"]


def test_db_tools_are_async() -> None:
    """这两个工具必须都是 async 函数，不能是同步函数里套 asyncio.run。

    `create_ticket` 的数据库连接绑在创建它的事件循环上，同步版被 LangChain
    丢进线程池执行时，症状是挂死或者乱码，不是一条干净的报错；
    `query_faq` 要 await 嵌入与 Milvus 客户端，同步函数根本没法写。
    """
    for name in ("query_faq", "create_ticket"):
        assert TOOLS_BY_NAME[name].coroutine is not None, name
