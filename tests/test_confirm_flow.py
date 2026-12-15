import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agent.graph import build_graph
from app.tools.builtins import register_builtins
from app.tools.catalog import catalog
from app.tools.registry import register_tool, reset_registry_for_tests
from tests.agent_fakes import ScriptedChatModel, call_chunks, make_deps, text_chunks

CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _fake_write_tool():
    from langchain_core.tools import tool

    @tool
    def fake_create_ticket(description: str) -> str:
        """创建工单。"""
        CALLS.append(description)
        return "工单已创建：编号 T20261210001"

    reset_registry_for_tests()
    register_builtins()
    register_tool(fake_create_ticket, permission="write")
    catalog.reset_for_tests()
    CALLS.clear()
    yield
    reset_registry_for_tests()
    register_builtins()
    catalog.reset_for_tests()


def _input(text="帮我建个工单", msg_id="h1"):
    return {
        "messages": [HumanMessage(text, id=msg_id)],
        "user_message": text,
        "turn_id": "t1",
        "conversation_id": 1,
        "session_id": "s1",
        "user_id": "u1",
        "tool_snapshot": catalog.snapshot(),
    }


@pytest.mark.asyncio
async def test_confirm_executes_ticket_once():
    model = ScriptedChatModel([
        call_chunks(("fake_create_ticket", '{"description": "屏幕坏了"}', "c1")),
        text_chunks("工单已创建，编号 T20261210001"),
    ])
    graph = build_graph(make_deps(model=model), InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}

    first = await graph.ainvoke(_input(), config)
    assert "__interrupt__" in first
    assert first["__interrupt__"][0].value["type"] == "ticket_preview"
    assert CALLS == []

    second = await graph.ainvoke(
        Command(resume={"decision": "confirm"}), config
    )
    assert CALLS == ["屏幕坏了"]
    assert "T20261210001" in second["reply"]
    tool_messages = [m for m in second["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages and "T20261210001" in tool_messages[0].content


@pytest.mark.asyncio
async def test_continuation_view_includes_tool_pair_once():
    model = ScriptedChatModel([
        call_chunks(("fake_create_ticket", '{"description": "屏幕坏了"}', "c1")),
        text_chunks("工单已创建，编号 T20261210001"),
    ])
    graph = build_graph(make_deps(model=model), InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}
    await graph.ainvoke(_input(), config)
    await graph.ainvoke(Command(resume={"decision": "confirm"}), config)

    last = model.received[-1]
    human_texts = [m.text for m in last if isinstance(m, HumanMessage)]
    assert human_texts.count("帮我建个工单") == 1
    assert any(isinstance(m, AIMessage) and m.tool_calls for m in last)
    assert any(
        isinstance(m, ToolMessage) and "T20261210001" in m.content
        for m in last
    )


@pytest.mark.asyncio
async def test_cancel_does_not_execute_and_marks_denied(monkeypatch):
    recorded = []
    from app.tools import audit as audit_mod

    async def fake_record(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(audit_mod, "record_tool_audit", fake_record)

    model = ScriptedChatModel([
        call_chunks(("fake_create_ticket", '{"description": "屏幕坏了"}', "c1")),
        text_chunks("好的，已取消建单。"),
    ])
    graph = build_graph(make_deps(model=model), InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}
    await graph.ainvoke(_input(), config)
    second = await graph.ainvoke(
        Command(resume={"decision": "cancel"}), config
    )
    assert CALLS == []
    tool_messages = [m for m in second["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages and "没有创建" in tool_messages[0].content
    assert any(row["status"] == "权限拒绝" for row in recorded)


@pytest.mark.asyncio
async def test_new_message_after_interrupt_clears_pending():
    model = ScriptedChatModel([
        call_chunks(("fake_create_ticket", '{"description": "屏幕坏了"}', "c1")),
        text_chunks("新问题的回答"),
    ])
    graph = build_graph(make_deps(model=model), InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}
    await graph.ainvoke(_input(), config)

    result = await graph.ainvoke(_input("新问题", msg_id="h2"), config)
    assert result.get("pending_write") is None
    assert "新问题的回答" in result.get("reply", "")
