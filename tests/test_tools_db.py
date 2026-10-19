"""两个真查库的工具：`query_faq` 与 `create_ticket`。

SQL 语义（LIKE 转义、取前 N 条）已经在 `test_repositories_faq.py` /
`test_repositories_tickets.py` 里钉过了，这里**不重复测仓储**——测的是工具层
多出来的那三件事：

1. **查不到 ≠ 失败**。`ok=False` 的意思是"工具没跑成"，不是"没查到"。
   查不到是 `ok=True, not_found=True` + 一句明说没有的话，这个区别决定了
   回灌给模型的语气，也决定编排层落不落这一对轨迹（没找到不落，故障照写）。
2. **`create_ticket` 从 contextvar 拿会话**（spec §6.5），签名里不许有它。
3. **`ticket_type` 是三个值不是九个**（spec §5.3）——复用了 ch01 的
   `IssueType` 就是数据库层的 `DataError`。
"""

import pytest
from sqlalchemy import select

from app.models import Conversation, Faq, Ticket
from app.repositories.conversations import create_conversation
from app.tools import ALL_TOOLS, TOOLS_BY_NAME
from app.tools.runner import current_conversation_id, run_tool, set_current_conversation
from app.tools.ticket import create_ticket


def _call(name: str, args: dict, call_id: str = "call_1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.fixture
def db_tools(sqlite_session_factory, monkeypatch):
    """把工具自己开的事务指到 SQLite 上。

    打在**工具模块**上而不是 `app.db` 上：两个工具用的是
    `from app.db import async_session_factory`，名字在建模块时就绑好了，
    改 `app.db` 里那个改名不影响已导入的引用。同一个坑 ch01 的
    `test_lifespan.py` 也踩过一次。
    """
    monkeypatch.setattr("app.tools.faq.async_session_factory", sqlite_session_factory)
    monkeypatch.setattr("app.tools.ticket.async_session_factory", sqlite_session_factory)
    return sqlite_session_factory


async def _seed_faq(session, question: str, answer: str, category: str = "售后") -> None:
    session.add(Faq(question=question, answer=answer, category=category))
    await session.commit()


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
    async def test_returns_the_matching_answer(
        self, db_tools, sqlite_session_factory
    ) -> None:
        """验收 2 的路径：命中种子数据并把它带回给模型。"""
        async with sqlite_session_factory() as s:
            await _seed_faq(
                s, "退货政策是什么？", "自签收之日起 7 天内可申请无理由退货。"
            )

        out = await run_tool(
            TOOLS_BY_NAME["query_faq"], _call("query_faq", {"question": "退货政策"})
        )

        assert out.ok is True
        assert "7 天" in out.content
        assert "退货政策是什么" in out.content

    @pytest.mark.asyncio
    async def test_reports_miss_for_unknown_keyword(
        self, db_tools, sqlite_session_factory
    ) -> None:
        """验收 3：查不到就是查不到，不许返回不相干的条目凑数。

        `ok is True` 是这条的重点——**查不到不是失败**。`not_found is True`
        是另一层：它和"跑失败"分开，编排层才不会把"没问到"写进历史。
        种子库里全是退货、发票、发货这类条目，搜「邮费」一条都不沾边。
        """
        async with sqlite_session_factory() as s:
            await _seed_faq(s, "退货政策是什么？", "七天无理由。", category="售后")
            await _seed_faq(s, "发票怎么开？", "确认收货后 3 个工作日。", category="支付")

        out = await run_tool(
            TOOLS_BY_NAME["query_faq"], _call("query_faq", {"question": "邮费是多少"})
        )

        assert out.ok is True  # 工具跑成了，只是没查到
        assert out.not_found is True  # 编排层据此不落这一对轨迹
        assert "没有找到" in out.content
        assert "退货" not in out.content  # 尤其不能把不相干的条目塞回来

    @pytest.mark.asyncio
    async def test_wildcard_in_question_does_not_dump_the_table(
        self, db_tools, sqlite_session_factory
    ) -> None:
        """Review Focus 2 在工具层的复现：模型原样转述了用户那句「满 100 减 20%」。

        工具层必须**原样透传**给仓储、不许自己做任何清洗——转义的责任在
        仓储那一层。这里钉的是"透传"这件事：工具要是顺手 strip 掉 % 或者
        去拼 SQL，转义那几条测试就白写了。
        """
        async with sqlite_session_factory() as s:
            await _seed_faq(s, "满减怎么计算？", "按实付金额计算。", category="支付")
            await _seed_faq(s, "退货政策是什么？", "七天无理由。", category="售后")

        out = await run_tool(
            TOOLS_BY_NAME["query_faq"],
            _call("query_faq", {"question": "满 100 减 20% 怎么算"}),
        )

        assert out.ok is True
        assert out.not_found is True
        assert "没有找到" in out.content
        assert "退货" not in out.content  # 一个 % 不该把全表捞出来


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
    """两个查库的工具必须是 async 函数，不能是同步函数里套 asyncio.run。

    同步版的 `ainvoke` 会被 LangChain 丢进线程池执行，而
    `async_session_factory` 的连接绑在创建它的事件循环上——在线程里
    新起一个循环去用它，症状是挂死或者乱码，不是一条干净的报错。
    """
    for name in ("query_faq", "create_ticket"):
        assert TOOLS_BY_NAME[name].coroutine is not None, name
