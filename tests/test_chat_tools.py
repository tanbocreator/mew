"""单轮工具链的编排（spec §7）。

三条最容易静默错的规矩，这个文件各钉一条：

1. **落库的四条消息要成对。** `assistant(tool_calls)` 和 `tool` 必须一起进
   或一起不进——少了 tool 那一半，下一轮把这段历史喂回上游是**协议违规**
   （OpenAI 要求每个 tool_call 都有对应的 tool 消息），而报错要到下一轮才出现，
   那时已经离现场很远了。
2. **第二轮不绑工具**（spec §7.3）。这是"只做单轮"最硬的保证，而它只体现
   在 `bind_tools` 被调了几次上。
3. **断连不留半条工具轨迹**（Review Focus 4）。
4. **没找到就不落，故障照写**（用户 2026-10-19 的规矩）。跳过的是整对，
   不是只跳过 tool 那一条——只跳一半正好撞上第 1 条的协议违规。

走的全是生产代码路径：真路由、真工具、真仓储、真 SQLite、真写队列。
只有上游模型是假的（吐的还是真 `AIMessageChunk`，且按真上游的分片形状吐）。
"""

import asyncio
import json

import pytest
from langchain_core.messages import ToolMessage
from sqlalchemy import select

from app.config import settings
from app.models import Message
from app.prompts.customer_service import REFUSAL_REPLY
from app.rag.gate import EvidenceDecision
from app.rag.query_understanding import QueryPlan
from app.rag.retrieval import RetrievedChunk
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many
from app.routers.chat import _execute_tool, _stream_reply
from app.tools import ALL_TOOLS
from app.tools.runner import (
    ToolOutcome,
    TurnArtifacts,
    current_conversation_id,
    current_turn_artifacts,
    set_current_conversation,
)
from tests.conftest import FakeToolModel, flush, sse_events


def _body(session_id="s1", message="订单 1001 的物流到哪了") -> dict:
    return {"session_id": session_id, "user_id": "visitor-1", "message": message}


async def _seed_turn(factory, message="你好") -> int:
    """建会话 + 写下 user 消息，模拟依赖阶段已经做完的事。

    断连那几条不走 HTTP，用的是 `_stream_reply` 直驱，所以得自己把这一行
    摆好——ch02 起 user 消息归依赖阶段管（spec §4.4）。
    """
    async with factory() as session:
        conversation_id = await create_conversation(session, user_id="u-tools")
        await append_many(
            session, [MessageRow(conversation_id, "user", message, None, None)]
        )
    return conversation_id


async def _full_rows(factory) -> list[Message]:
    """整库的消息行，带 `tool_calls`——`message_rows` 只给 (role, content)。"""
    async with factory() as session:
        return list(await session.scalars(select(Message).order_by(Message.id)))


def _patch_faq(monkeypatch, *, hits, decision):
    """把 query_faq 的改写/检索/闸门/写池全部换成内存里的确定结果。

    路由这一层只关心"工具给了什么"，检索质量由 `test_rag_*.py` 负责；
    真调用会打 Ollama / Milvus / 上游，测试既慢又不稳定。
    """

    async def fake_plan(question):
        return QueryPlan(question, [])

    async def fake_retrieve(question, **kwargs):
        return hits

    async def fake_assess(question, hits):
        return decision

    async def fake_record(**kwargs):
        return True

    monkeypatch.setattr("app.tools.faq.build_query_plan", fake_plan)
    monkeypatch.setattr("app.tools.faq.retrieve", fake_retrieve)
    monkeypatch.setattr("app.tools.faq.assess_evidence", fake_assess)
    monkeypatch.setattr("app.tools.faq.record_low_confidence", fake_record)


def _faq_hits(n: int = 2) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=i,
            score=0.9,
            rerank_score=0.8,
            category="配送与运费",
            questions=f"问{i}",
            answer=f"答{i}",
            section_path="配送与运费 > 运费标准",
            content_type="policy",
            is_key_clause=False,
        )
        for i in range(1, n + 1)
    ]


# ── 事件序列 ──


@pytest.mark.asyncio
async def test_tool_round_emits_start_end_then_final_answer(client_with_tools):
    """一轮有工具的对话：tool_start → tool_end → 最终回答 token → done。"""
    resp = await client_with_tools.post("/api/chat", json=_body())
    assert resp.status_code == 200

    evs = sse_events(resp.text)
    assert [e for e, _ in evs] == [
        "tool_start",
        "tool_end",
        "token",
        "token",
        "done",
    ]
    start = evs[0][1]
    assert start["name"] == "query_order"
    assert start["args"] == {"order_id": "1001"}  # 累加后的对象，不是字符串碎片
    end = evs[1][1]
    assert end["name"] == "query_order"
    assert end["ok"] is True
    assert end["not_found"] is False  # 页面靠它区分「已完成」和「没查到」
    assert end["elapsed_ms"] >= 0
    assert [d["text"] for e, d in evs if e == "token"] == ["您的订单", "已发货"]


@pytest.mark.asyncio
async def test_preamble_tokens_are_pushed_before_tool_start(_wired_client):
    """第一轮的前言**照推**（spec §7.1），不缓冲。

    用户在等工具的那几百毫秒里看到的应该是"我看一下"而不是一个卡住的界面。
    附带记录一个实测事实（spec §12 条 2）：真上游**不一定**吐前言，同一天
    四次采样里三次吐了、一次一个字都没吐——所以断言只能是"有前言时它在前面"，
    不能是"必有前言"。
    """
    model = FakeToolModel(preamble=("我看一下", "您的订单"))
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    assert [e for e, _ in sse_events(resp.text)] == [
        "token",
        "token",
        "tool_start",
        "tool_end",
        "token",
        "token",
        "done",
    ]


@pytest.mark.asyncio
async def test_no_tool_call_path_behaves_like_ch01(_wired_client):
    """模型没调工具 → 行为与 ch01 一模一样（零回归）。

    绑了工具不代表模型一定用。寒暄、业务内问答走的还是原来的路：一次
    `astream`，token 直推。
    """
    model = FakeToolModel(tool_calls=[], answer=("您", "好"))
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    assert [e for e, _ in sse_events(resp.text)] == ["token", "token", "done"]
    assert len(model.bindings) == 1  # 第一轮还是绑了，只是模型没用


# ── 第二轮：摘掉工具 ──


@pytest.mark.asyncio
async def test_second_round_is_not_bound_to_tools(_wired_client):
    """第二轮**不 bind_tools**（spec §7.3）。

    摘掉而不是"绑着但忽略"：这是对"只做单轮"最硬的保证——模型压根无从再调。
    绑着的话它每多一次机会就多一次胡说八道，而我们并不打算处理第二个工具调用。
    """
    model = FakeToolModel()
    async with _wired_client(model) as client:
        await client.post("/api/chat", json=_body())

    assert len(model.bindings) == 1
    assert [t.name for t in model.bindings[0]] == [t.name for t in ALL_TOOLS]


@pytest.mark.asyncio
async def test_second_round_receives_the_tool_result(_wired_client):
    """第二轮拿到的消息列表里，工具结果是真的。

    假模型按"有没有 ToolMessage"判断自己在第几轮，所以这条顺带验了那个前提。
    只断言"astream 被调了两次"的话，一个把上一轮原样重发的实现也是绿的。
    """
    model = FakeToolModel()
    async with _wired_client(model) as client:
        await client.post("/api/chat", json=_body())

    second = model.received[1]
    assert isinstance(second[-1], ToolMessage)
    assert second[-1].tool_call_id == "call_abc"
    assert "1001" in second[-1].content  # query_order 的结果（mock 会回显订单号）
    assert second[-2].tool_calls[0]["name"] == "query_order"


@pytest.mark.asyncio
async def test_preamble_lands_on_the_tool_call_row_not_the_final_answer(
    _wired_client, write_queue, sqlite_session_factory
):
    """模型"边说边调"的那半句，归到 `assistant(tool_calls)` 那一行去。

    归错的后果不是报错，是**历史读乱了**：前言跑到最终回答那一行，下一轮
    裁剪时模型看到的是"我问了 → 助手只说了句'我看一下' → 助手又说了答案"，
    中间那次工具调用看起来像是没发生过。第二轮收到的 AIMessage 也得带它，
    否则上下文里凭空少一句。
    """
    model = FakeToolModel(preamble=("我看一下",))
    async with _wired_client(model) as client:
        await client.post("/api/chat", json=_body())
    await flush(write_queue)

    rows = await _full_rows(sqlite_session_factory)
    assert rows[1].content == "我看一下"  # 前言在 tool_calls 那一行
    assert rows[1].tool_calls is not None
    assert rows[3].content == "您的订单已发货"  # 最终回答是干净的
    assert model.received[1][-2].content == "我看一下"  # 第二轮也看得到


@pytest.mark.asyncio
async def test_execute_tool_restores_the_previous_conversation_context():
    """工具跑完要把 contextvar **还原**回调用前的值，而不是留一个在那儿。

    不还原的话，同一个 context 上后面的请求会带着上一个会话的 id——症状是
    工单挂到了别人的会话上。

    **这条刻意不走 HTTP**，直接驱动 `_execute_tool`：请求处理跑在另一个
    context 里，那儿 set 的值测试这边看不见，所以走 HTTP 写的
    `assert current_conversation_id.get() is None` **永远为真**——把
    `finally` 里的 reset 整行删掉，它照样绿。这是变异验证抓出来的
    （删掉 reset → 18 passed），原来那条断言就是一句白说的话。

    先塞个哨兵再调，钉的是"还原"而不是"清成 None"：`reset(token)` 回到的是
    调用前的值，换成 `set(None)` 会把这个哨兵冲掉。
    """
    token = set_current_conversation(999)
    try:
        outcome = await _execute_tool(
            {
                "name": "query_order",
                "args": {"order_id": "1001"},
                "id": "call_1",
                "type": "tool_call",
            },
            42,
            TurnArtifacts(),
        )
        # 断言必须赶在下面那个 reset 之前：放到 finally 之后，测试自己的
        # 这次 reset 会把证据抹掉，漏 reset 的实现又变成绿的。
        assert current_conversation_id.get() == 999
    finally:
        current_conversation_id.reset(token)

    assert outcome.ok is True


@pytest.mark.asyncio
async def test_hit_emits_citations_after_tool_end(
    _wired_client, write_queue, sqlite_session_factory, monkeypatch
):
    """命中证据：`tool_start → tool_end → citations → token → done`。

    引用快照必须在工具返回时抓稳（spec §11.5），回答开始后再查库，断连或
    写队列丢弃时就丢引用。落库仍是原来那四条：user、assistant(tool_calls)、
    tool、assistant。
    """
    hits = _faq_hits(2)
    _patch_faq(
        monkeypatch, hits=hits, decision=EvidenceDecision("ok", None, hits)
    )
    model = FakeToolModel(
        tool_calls=(("query_faq", '{"question": "邮费是多少"}', "call_faq"),)
    )
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body(message="邮费是多少"))
    await flush(write_queue)

    evs = sse_events(resp.text)
    assert [e for e, _ in evs] == [
        "tool_start",
        "tool_end",
        "citations",
        "token",
        "token",
        "done",
    ]
    citations = [d for e, d in evs if e == "citations"][0]
    assert len(citations["items"]) == 2
    first = citations["items"][0]
    assert first == {
        "n": 1,
        "chunk_id": 1,
        "category": "配送与运费",
        "section_path": "配送与运费 > 运费标准",
        "question": "问1",
        "answer": "答1",
    }
    assert citations["items"][1]["n"] == 2

    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]


@pytest.mark.asyncio
async def test_faq_not_found_short_circuits_with_fixed_reply(
    _wired_client, write_queue, sqlite_session_factory, monkeypatch
):
    """`query_faq` 没查到：不进入第二轮，直接用固定拒答话术。

    与 ch02 的处理不同：ch02 会把"没查到"回灌给模型让它组织回答；ch04 起
    拒答是**确定性**的，模型自由发挥很容易滑回"我帮您查一下"或拿常识补。
    落库只剩 user + assistant(REFUSAL_REPLY)，工具轨迹整对不落。
    """
    _patch_faq(
        monkeypatch, hits=[], decision=EvidenceDecision("not_found", None, [])
    )
    model = FakeToolModel(
        tool_calls=(("query_faq", '{"question": "邮费是多少"}', "call_faq"),)
    )
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body(message="邮费是多少"))
    await flush(write_queue)

    evs = sse_events(resp.text)
    assert [e for e, _ in evs] == ["tool_start", "tool_end", "token", "done"]
    end = evs[1][1]
    assert end["not_found"] is True
    assert end["refused"] is False
    assert [d["text"] for e, d in evs if e == "token"] == [REFUSAL_REPLY]
    assert "citations" not in [e for e, _ in evs]
    assert len(model.received) == 1  # 没有第二轮

    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant"]
    assert rows[1].content == REFUSAL_REPLY
    assert rows[1].tool_calls is None


@pytest.mark.asyncio
async def test_faq_refused_short_circuits_with_fixed_reply(
    _wired_client, write_queue, sqlite_session_factory, monkeypatch
):
    """证据不足（有候选但过不了闸门）：与没查到走同一条确定性拒答。"""
    hits = _faq_hits(1)
    _patch_faq(
        monkeypatch,
        hits=hits,
        decision=EvidenceDecision(
            "refused", "证据只提到配送范围", hits, source="self_check"
        ),
    )
    model = FakeToolModel(
        tool_calls=(("query_faq", '{"question": "邮费是多少"}', "call_faq"),)
    )
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body(message="邮费是多少"))
    await flush(write_queue)

    evs = sse_events(resp.text)
    assert [e for e, _ in evs] == ["tool_start", "tool_end", "token", "done"]
    end = evs[1][1]
    assert end["refused"] is True
    assert end["not_found"] is False
    assert [d["text"] for e, d in evs if e == "token"] == [REFUSAL_REPLY]
    assert len(model.received) == 1

    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant"]
    assert rows[1].content == REFUSAL_REPLY


@pytest.mark.asyncio
async def test_preamble_is_kept_in_refusal_persistence(
    _wired_client, write_queue, sqlite_session_factory, monkeypatch
):
    """拒答轮的前言已经推给用户看过，必须跟着落库。

    用户看到的是"我查一下" → "抱歉，知识库里没有足够可靠的依据…"。
    只落后半句的话，下一轮回看历史会发现客服凭空说了句拒答，前半句消失。
    """
    _patch_faq(
        monkeypatch, hits=[], decision=EvidenceDecision("not_found", None, [])
    )
    model = FakeToolModel(
        preamble=("我查一下",),
        tool_calls=(("query_faq", '{"question": "邮费是多少"}', "call_faq"),),
    )
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body(message="邮费是多少"))
    await flush(write_queue)

    tokens = [d["text"] for e, d in sse_events(resp.text) if e == "token"]
    assert tokens == ["我查一下", REFUSAL_REPLY]

    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant"]
    assert rows[1].content == "我查一下" + REFUSAL_REPLY


@pytest.mark.asyncio
async def test_other_tool_not_found_still_goes_to_second_round(
    _wired_client, monkeypatch
):
    """只有 `query_faq` 的没查到会短路；其他工具保持 ch02 行为。

    `query_order` 查无此单时仍要把"没查到"回灌给模型组织回答——它不是
    知识库检索，没有"证据不足"的闸门，也不该被固定话术顶掉。
    """
    calls = []

    async def fake_run_tool(tool, tool_call, **kwargs):
        calls.append(tool.name)
        return ToolOutcome(
            tool_call_id=tool_call["id"],
            name=tool.name,
            ok=True,
            content="没有找到订单 1001",
            elapsed_ms=1,
            not_found=True,
        )

    monkeypatch.setattr("app.routers.chat.run_tool", fake_run_tool)
    model = FakeToolModel()
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    evs = sse_events(resp.text)
    assert [e for e, _ in evs] == [
        "tool_start",
        "tool_end",
        "token",
        "token",
        "done",
    ]
    assert evs[1][1]["not_found"] is True
    assert calls == ["query_order"]
    assert len(model.received) == 2  # 第二轮照常发生


@pytest.mark.asyncio
async def test_query_faq_uses_rag_timeout_and_zero_retries(monkeypatch):
    """`query_faq` 的链路比普通工具长，超时单独给、且不重试。

    改写 + 嵌入 + 检索 + 重排 + 自评，任何一步抖动重试一次就是双倍等待；
    证据不足/没查到都是确定结果，重试不会让证据变多。
    """
    seen = []

    async def fake_run_tool(tool, tool_call, **kwargs):
        seen.append((tool.name, kwargs))
        return ToolOutcome(
            tool_call_id=tool_call["id"],
            name=tool.name,
            ok=True,
            content="ok",
            elapsed_ms=1,
        )

    monkeypatch.setattr("app.routers.chat.run_tool", fake_run_tool)

    await _execute_tool(
        {"name": "query_faq", "args": {"question": "邮费"}, "id": "c1", "type": "tool_call"},
        1,
        TurnArtifacts(),
    )
    await _execute_tool(
        {"name": "query_order", "args": {"order_id": "1"}, "id": "c2", "type": "tool_call"},
        1,
        TurnArtifacts(),
    )

    assert seen[0] == (
        "query_faq",
        {"timeout_seconds": settings.rag_tool_timeout_seconds, "max_retries": 0},
    )
    assert seen[1] == ("query_order", {})


@pytest.mark.asyncio
async def test_execute_tool_restores_artifacts_context():
    """工具跑完要把 `current_turn_artifacts` 还原回调用前的值。

    不还原的话，同一个 context 上后面的轮次会拿到上一轮的引用——症状是
    答案里的 `[n]` 指向上一轮的证据。
    """
    sentinel = TurnArtifacts()
    token = current_turn_artifacts.set(sentinel)
    try:
        await _execute_tool(
            {
                "name": "query_order",
                "args": {"order_id": "1001"},
                "id": "call_1",
                "type": "tool_call",
            },
            42,
            TurnArtifacts(),
        )
        assert current_turn_artifacts.get() is sentinel
    finally:
        current_turn_artifacts.reset(token)


@pytest.mark.asyncio
async def test_disconnect_after_citations_still_persists_tool_trace(
    write_queue, sqlite_session_factory, monkeypatch
):
    """读到 citations 后客户端断开：工具对必须已经成对在队列里。

    引用事件在工具返回后立刻推；如果落库放在推引用之后，断连就会把这一对
    丢掉——用户重连后历史里只剩 user，看不见那次真实发生过的查询。
    """
    hits = _faq_hits(1)
    _patch_faq(
        monkeypatch, hits=hits, decision=EvidenceDecision("ok", None, hits)
    )
    conversation_id = await _seed_turn(sqlite_session_factory, "邮费是多少")
    model = FakeToolModel(
        tool_calls=(("query_faq", '{"question": "邮费是多少"}', "call_faq"),)
    )

    agen = _stream_reply(model, [], conversation_id, write_queue, "s1")
    async for event in agen:
        if event.event == "citations":
            break
    await agen.aclose()

    await flush(write_queue)
    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant", "tool"]
    assert rows[1].tool_calls[0]["id"] == "call_faq"
    assert rows[2].tool_call_id == "call_faq"


@pytest.mark.asyncio
async def test_tool_failure_is_still_persisted(
    _wired_client, write_queue, sqlite_session_factory
):
    """故障照写——和"没找到"相反（用户 2026-10-19 的规矩的后半句）。

    故障是有诊断价值的记录：查回历史能看出"上一轮工具真的挂过"，
    而"没找到"只是这一轮没问到。参数校验失败是最省事的故障造法
    （`order_id` 缺失，pydantic 在进函数体之前就拦下）。
    """
    model = FakeToolModel(tool_calls=(("query_order", '{"oops": 1}', "call_bad"),))
    async with _wired_client(model) as client:
        await client.post("/api/chat", json=_body())
    await flush(write_queue)

    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[2].content.startswith("参数不合法")  # 故障原话留在库里


@pytest.mark.asyncio
async def test_invalid_tool_arguments_are_fed_back_and_persisted(
    _wired_client, write_queue, sqlite_session_factory
):
    """参数是合法 JSON、但不是对象（`null` / `[]` / `"str"`）。

    LangChain 把这种调用放进 `invalid_tool_calls`，`tool_calls` 里一条都没有。
    静默把它当"没调工具"，用户会看到一张**空白回复卡**（实测事件流只剩
    `done`）；若第一轮已经推过前言，前言还会被当成最终回答落库。
    这里按**故障**处理：推 tool_start / tool_end、回灌一句人话，故障照写。
    """
    model = FakeToolModel(tool_calls=(("query_order", "null", "call_bad"),))
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    evs = sse_events(resp.text)
    assert [e for e, _ in evs] == [
        "tool_start",
        "tool_end",
        "token",
        "token",
        "done",
    ]
    assert evs[0][1]["name"] == "query_order"
    assert evs[1][1]["ok"] is False
    assert evs[1][1]["not_found"] is False

    second_round = model.received[1]
    tool_messages = [m for m in second_round if isinstance(m, ToolMessage)]
    assert tool_messages and "无法解析" in tool_messages[0].content

    await flush(write_queue)
    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert "无法解析" in rows[2].content


@pytest.mark.asyncio
async def test_missing_tool_call_id_is_supplied_before_persisting(
    _wired_client, write_queue, sqlite_session_factory
):
    """上游没给 tool call id 时补一个，且回灌与落库用的是同一个。

    `id=None` 会让 LangChain 返回裸 dict，编排在 `message.content` 上炸成
    `error` 事件；就算不炸，`tool_calls[0].id` 与 `tool_call_id=None` 也会
    在下一轮读历史时变成协议违规。所以 id 必须在进入编排时补齐。
    """
    model = FakeToolModel(tool_calls=(("query_order", '{"order_id": "1001"}', None),))
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    evs = sse_events(resp.text)
    assert [e for e, _ in evs] == [
        "tool_start",
        "tool_end",
        "token",
        "token",
        "done",
    ]
    assert evs[1][1]["ok"] is True

    await flush(write_queue)
    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    call_id = rows[1].tool_calls[0]["id"]
    assert call_id
    assert rows[2].tool_call_id == call_id


@pytest.mark.asyncio
async def test_multiple_tool_calls_only_the_first_one_runs(_wired_client):
    """模型一次给多个调用时只做第一个，其余丢弃（spec §7.2）。

    单轮约束下的取舍：做第二个就要做第三轮，而本章不做 Agent 循环。
    丢弃而不是报错——模型多调一个是它的自由，不该让用户看到失败。
    """
    model = FakeToolModel(
        tool_calls=[
            ("query_order", '{"order_id": "1001"}', "call_1"),
            ("query_product", '{"product_id": "P1"}', "call_2"),
        ]
    )
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    starts = [d for e, d in sse_events(resp.text) if e == "tool_start"]
    assert [d["name"] for d in starts] == ["query_order"]


# ── 落库 ──


@pytest.mark.asyncio
async def test_tool_messages_are_persisted_in_order(
    client_with_tools, write_queue, sqlite_session_factory
):
    """一轮工具对话落四条消息，顺序与 spec §7.4 的表一致。"""
    await client_with_tools.post("/api/chat", json=_body())
    await flush(write_queue)

    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[0].content == "订单 1001 的物流到哪了"
    assert rows[1].content is None  # 没有前言就是 None，不是空串
    assert rows[1].tool_calls[0]["function"]["name"] == "query_order"
    assert rows[2].tool_call_id == "call_abc"
    assert rows[3].content == "您的订单已发货"
    assert rows[3].tool_calls is None


@pytest.mark.asyncio
async def test_tool_calls_are_stored_in_openai_wire_format(
    client_with_tools, write_queue, sqlite_session_factory
):
    """`arguments` 存的是 **JSON 字符串**，不是对象（spec §7.4）。

    这一列存原样线格式，读回来时 `rows_to_langchain` 会 `json.loads` 它。
    存成对象的话，`json.loads` 一个 dict 直接 TypeError——而报错发生在
    **下一轮**读历史的时候，离写入点隔了一整个请求。
    """
    await client_with_tools.post("/api/chat", json=_body())
    await flush(write_queue)

    call = (await _full_rows(sqlite_session_factory))[1].tool_calls[0]
    assert call["type"] == "function"
    assert call["id"] == "call_abc"
    assert isinstance(call["function"]["arguments"], str)
    assert json.loads(call["function"]["arguments"]) == {"order_id": "1001"}


@pytest.mark.asyncio
async def test_persisted_history_reloads_into_a_valid_tool_round(
    client_with_tools, write_queue, sqlite_session_factory
):
    """存进去的四条能原样还原成 LangChain 消息，且形状合法。

    这条是"落库"与"下一轮读历史"之间的接头测试：两边各自绿、
    拼起来错（比如 arguments 存成了对象、tool_call_id 对不上）是最常见的
    破法，而它的症状要到用户发第二条消息时才出现。

    合法性判据用的是上游的硬要求：每个 `tool_call` 的 id 都得有对应的
    `ToolMessage`。
    """
    from app.memory import rows_to_langchain
    from app.repositories.messages import recent

    await client_with_tools.post("/api/chat", json=_body())
    await flush(write_queue)

    all_rows = await _full_rows(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        rows = await recent(session, all_rows[0].conversation_id, 40)
    messages = rows_to_langchain(rows)

    assert [type(m).__name__ for m in messages] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]
    called_ids = {c["id"] for c in messages[1].tool_calls}
    answered_ids = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    assert called_ids == answered_ids  # 没有悬空的 tool_call
    assert messages[1].tool_calls[0]["args"] == {"order_id": "1001"}  # 还原成对象


# ── Review Focus ──


@pytest.mark.asyncio
async def test_truncated_arguments_before_any_pair_is_fed_back(_wired_client):
    """Review Focus 1：上游给的 `arguments` 是截断的 JSON。

    机制和计划里写的不一样（实测见 dev-notes 阶段 8）：LangChain **不抛
    `JSONDecodeError`**，它跑一遍 partial-JSON 修复，`invalid_tool_calls`
    也始终是空的。修复结果分两种，这条测的是能兜住的那一种：

    - **截断在第一个键值对成形之前** → `args` 变成 `{}` → pydantic 拦下
      （缺 order_id）→ 走"校验失败不重试、直接回灌"。← 这条
    - 截断在它之后 → JSON 被**补完整**，得到一个看着正常其实是错的参数。
      那一种我们察觉不到，见下面那条测试。

    所以这条防线其实是**参数校验**，不是 JSON 解析——顺带一个推论：
    **五个工具全都得有形参**，一个不收参数的工具会让空 args 直接过关。
    """
    model = FakeToolModel(tool_calls=[("query_order", '{"order_id":', "call_x")])
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    assert resp.status_code == 200
    evs = sse_events(resp.text)
    assert [e for e, _ in evs][:2] == ["tool_start", "tool_end"]
    assert evs[0][1]["args"] == {}  # 上游给的就是坏 JSON，我们没把它变成有效参数
    assert evs[1][1]["ok"] is False
    assert evs[-1][0] == "done"  # 整条链路没崩，第二轮照常收敛
    # 回灌给模型的是人话，不是异常堆栈
    assert "参数" in model.received[1][-1].content


@pytest.mark.asyncio
async def test_truncated_argument_value_is_silently_repaired(_wired_client):
    """**已知拦不住的一种**：截断发生在值里面。

    `'{"order_id": "10'` 会被 LangChain 补成 `{'order_id': '10'}`，一路畅通：
    校验通过、工具拿着一个错的订单号跑完，用户看到的是一份**别处**的物流。
    没有报错、没有 `invalid_tool_calls`、日志里也没有任何痕迹。

    ch02 **不做处理**，理由记在这里：要拦它得让上游保证不截断（做不到），
    或者给参数加格式校验（订单号有没有固定形状是业务决定的，本仓库没有）。
    真接上订单系统之后，这个错会以"查不到订单 10"的形式露出来——**那时才是
    加校验的地方**，而不是现在凭空编一条规则。

    所以这条测试**断言的是当前的（不理想的）行为**，不是期望行为。它红了
    说明 LangChain 改了修复策略——那多半是好消息，但得有人知道。
    """
    model = FakeToolModel(tool_calls=[("query_order", '{"order_id": "10', "call_x")])
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    evs = sse_events(resp.text)
    assert evs[0][1]["args"] == {"order_id": "10"}  # 补全了，不是 {} 也不是报错
    assert evs[1][1]["ok"] is True  # 校验通过——**这就是问题所在**


@pytest.mark.asyncio
async def test_unicode_tool_result_round_trips(
    _wired_client, sqlite_session_factory, monkeypatch, write_queue
):
    """Review Focus 3：工具结果含中文、emoji、换行，写库再读回来必须无损。

    走真 `query_faq` 的格式化路径（不是编一个字符串直接塞 ToolMessage）：
    "工具结果"这条路走的是 `run_tool` → 事件 → ToolMessage → 落库 → 读回，
    每一段都可能有自己的编码习惯，只测其中一段等于没测。
    """
    nasty = "退货要 🐱 完好\n第二行有换行\t还有制表符"

    async def fake_plan(question):
        return QueryPlan(question, [])

    async def fake_retrieve(question, **kwargs):
        return [
            RetrievedChunk(
                chunk_id=1,
                score=0.9,
                rerank_score=0.9,
                category="售后",
                questions="退货政策",
                answer=nasty,
                section_path=None,
                content_type="faq",
                is_key_clause=False,
            )
        ]

    async def fake_assess(question, hits):
        return EvidenceDecision("ok", None, hits)

    monkeypatch.setattr("app.tools.faq.build_query_plan", fake_plan)
    monkeypatch.setattr("app.tools.faq.retrieve", fake_retrieve)
    monkeypatch.setattr("app.tools.faq.assess_evidence", fake_assess)

    model = FakeToolModel(tool_calls=[("query_faq", '{"question": "退货"}', "call_faq")])
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())
    assert resp.status_code == 200

    # 1) 回灌给模型的内容没被二次转义
    assert nasty in model.received[1][-1].content
    # 2) 落库再读回来一字不差
    await flush(write_queue)
    tool_row = (await _full_rows(sqlite_session_factory))[2]
    assert tool_row.role == "tool"
    assert nasty in tool_row.content
    assert "🐱" in tool_row.content and "\n" in tool_row.content


@pytest.mark.asyncio
async def test_disconnect_during_tool_execution_leaves_no_partial_pair(
    write_queue, sqlite_session_factory, monkeypatch
):
    """Review Focus 4：工具执行期间客户端断连。

    期望（spec §5.1）：取消传播到工具协程；**不写半条工具轨迹**。
    "半条"具体指：写了 `assistant(tool_calls)` 却没写配对的 `tool`——那样
    历史里就留下一个永远等不到结果的 tool_call，下一轮喂给上游是协议违规，
    而故障现场已经消失了。

    前言那句是例外，它**要**写：用户确确实实看见了它，这一条沿用 ch01
    "断连也把已生成的部分写回历史"的规矩（否则用户重发时看到自己上一条
    消息后面空着）。

    `run_tool` 不吞 `CancelledError`（`tests/test_tool_runner.py` 有一条
    专门钉它），这里从编排层再钉一遍：取消要一路穿透到路由。
    """

    async def _cancelled(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr("app.routers.chat.run_tool", _cancelled)
    conversation_id = await _seed_turn(sqlite_session_factory, "订单 1001 到哪了")
    model = FakeToolModel(preamble=("我看一下",))

    agen = _stream_reply(model, [], conversation_id, write_queue, "s1")
    with pytest.raises(asyncio.CancelledError):
        async for _ in agen:
            pass

    await flush(write_queue)
    rows = await _full_rows(sqlite_session_factory)
    # 只有 user + 已推给用户的那句前言
    assert [(r.role, r.content) for r in rows] == [
        ("user", "订单 1001 到哪了"),
        ("assistant", "我看一下"),
    ]
    assert all(r.tool_calls is None for r in rows)  # 没有悬空的 tool_call
    assert not any(r.role == "tool" for r in rows)


@pytest.mark.asyncio
async def test_disconnect_during_the_final_round_keeps_the_tool_pair(
    write_queue, sqlite_session_factory
):
    """上一条的边界：工具跑完了、第二轮吐字时断连。

    这时 `assistant(tool_calls)` + `tool` 已经成对落库了，就该留着——它们是
    一段**合法**的历史（每个 tool_call 都有结果）。用户重连后看到的是：
    "你问了、我查了、我说了半句"。
    """
    conversation_id = await _seed_turn(sqlite_session_factory, "订单 1001 到哪了")
    model = FakeToolModel(answer_error=asyncio.CancelledError(), answer=("您的订单",))

    agen = _stream_reply(model, [], conversation_id, write_queue, "s1")
    with pytest.raises(asyncio.CancelledError):
        async for _ in agen:
            pass

    await flush(write_queue)
    rows = await _full_rows(sqlite_session_factory)
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[1].tool_calls[0]["id"] == "call_abc"
    assert rows[2].tool_call_id == "call_abc"
    assert rows[3].content == "您的订单"  # 已生成的那半句，照 ch01 的规矩留下


@pytest.mark.asyncio
async def test_unknown_tool_name_is_fed_back(_wired_client, write_queue, sqlite_session_factory):
    """模型编了一个不存在的工具名 → 回灌一句人话，不让整轮崩掉。

    绑了工具不等于模型只会从里面挑：真上游偶尔会吐出没见过的名字。
    """
    model = FakeToolModel(
        tool_calls=[("query_stock", '{"sku": "X"}', "call_z")], answer=("抱歉",)
    )
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    evs = sse_events(resp.text)
    assert evs[0][1]["name"] == "query_stock"
    assert evs[1][0] == "tool_end" and evs[1][1]["ok"] is False

    await flush(write_queue)
    tool_row = (await _full_rows(sqlite_session_factory))[2]
    assert tool_row.role == "tool"
    assert "query_stock" in tool_row.content


@pytest.mark.asyncio
async def test_empty_second_round_gets_a_fallback_sentence(_wired_client):
    """第二轮一个字都没吐 → 给一句兜底话术，不推空 token（spec §10）。

    推空的话前端渲染出来是"回复卡住了"，而用户不知道是该等还是该重发。
    兜底话术还得**分情况**：工具其实是成功的时候说"没查到"是假话，
    那时该说的是"我没整理清楚"。
    """
    model = FakeToolModel(answer=())
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json=_body())

    tokens = [d["text"] for e, d in sse_events(resp.text) if e == "token"]
    assert len(tokens) == 1 and tokens[0].strip()
