import asyncio
from typing import Annotated

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from pydantic import Field

from app.tools.engine import execute
from app.tools.format import format_result
from app.tools.runner import ToolNotFound, ToolRefusal
from app.tools.spec import spec_from_tool


def _call(name: str, args: dict, call_id: str = "c1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@tool
def ok_tool(text: str) -> str:
    """正常返回。"""
    return text


@tool
def fail_tool(text: str) -> str:
    """总是抛错。"""
    raise ValueError("boom")


@tool
def not_found_tool(text: str) -> str:
    """查不到。"""
    raise ToolNotFound("没有")


@tool
def refusal_tool(text: str) -> str:
    """证据不足。"""
    raise ToolRefusal("证据不足")


@tool
async def slow_tool(seconds: float) -> str:
    """慢工具。"""
    await asyncio.sleep(seconds)
    return "done"


@pytest.mark.asyncio
async def test_validation_rejects_missing_required():
    spec = spec_from_tool(ok_tool, source="builtin")
    outcome = await execute(_call("ok_tool", {}), conversation_id=1, spec=spec)
    assert outcome.ok is False
    assert "参数不合法" in outcome.content
    assert outcome.retries == 0


@pytest.mark.asyncio
async def test_validation_rejects_wrong_type():
    @tool
    def typed_tool(count: Annotated[int, Field(ge=1, le=5)]) -> str:
        """计数。"""
        return str(count)

    spec = spec_from_tool(typed_tool, source="builtin")
    outcome = await execute(
        _call("typed_tool", {"count": 9}), conversation_id=1, spec=spec
    )
    assert outcome.ok is False
    assert "参数不合法" in outcome.content


@pytest.mark.asyncio
async def test_write_denied_without_allow_write():
    spec = spec_from_tool(ok_tool, source="builtin", permission="write")
    outcome = await execute(
        _call("ok_tool", {"text": "x"}), conversation_id=1, spec=spec
    )
    assert outcome.ok is False and outcome.denied is True


@pytest.mark.asyncio
async def test_write_executes_with_allow_write():
    spec = spec_from_tool(ok_tool, source="builtin", permission="write")
    outcome = await execute(
        _call("ok_tool", {"text": "x"}),
        conversation_id=1,
        allow_write=True,
        spec=spec,
    )
    assert outcome.ok is True and outcome.content == "x"


@pytest.mark.asyncio
async def test_read_timeout_retries_once():
    spec = spec_from_tool(slow_tool, source="builtin")
    outcome = await execute(
        _call("slow_tool", {"seconds": 0.2}),
        conversation_id=1,
        timeout_seconds=0.05,
        max_retries=1,
        spec=spec,
    )
    assert outcome.ok is False and outcome.timed_out is True
    assert outcome.retries == 1 and outcome.elapsed_ms >= 100


@pytest.mark.asyncio
async def test_write_timeout_never_retries():
    spec = spec_from_tool(slow_tool, source="builtin", permission="write")
    outcome = await execute(
        _call("slow_tool", {"seconds": 0.2}),
        conversation_id=1,
        timeout_seconds=0.05,
        allow_write=True,
        spec=spec,
    )
    assert outcome.ok is False and outcome.timed_out is True
    assert outcome.retries == 0


@pytest.mark.asyncio
async def test_generic_exception_not_retried():
    spec = spec_from_tool(fail_tool, source="builtin")
    outcome = await execute(
        _call("fail_tool", {"text": "x"}), conversation_id=1, spec=spec
    )
    assert outcome.ok is False and outcome.retries == 0
    assert "执行出错" in outcome.content


@pytest.mark.asyncio
async def test_not_found_is_not_failure():
    spec = spec_from_tool(not_found_tool, source="builtin")
    outcome = await execute(
        _call("not_found_tool", {"text": "x"}), conversation_id=1, spec=spec
    )
    assert outcome.ok is True and outcome.not_found is True


@pytest.mark.asyncio
async def test_refusal_is_not_failure():
    spec = spec_from_tool(refusal_tool, source="builtin")
    outcome = await execute(
        _call("refusal_tool", {"text": "x"}), conversation_id=1, spec=spec
    )
    assert outcome.ok is True and outcome.refused is True


@pytest.mark.asyncio
async def test_unknown_tool_returns_friendly_message():
    outcome = await execute(_call("nope", {}), conversation_id=1)
    assert outcome.ok is False
    assert "没有名为" in outcome.content


def test_default_format_keeps_chinese():
    spec = spec_from_tool(ok_tool, source="mcp:test")
    message = ToolMessage(
        content="",
        tool_call_id="c1",
        artifact={"structured_content": {"名称": "猫粮"}},
    )
    text = format_result(spec, message)
    assert "猫粮" in text
    assert "\\u732b" not in text


def test_default_format_reads_mcp_text_json_blocks():
    """FastMCP 的 dict 返回值走文本块、artifact 为空；要能解析回对象。"""
    spec = spec_from_tool(ok_tool, source="mcp:test")
    message = ToolMessage(
        content=[{"type": "text", "text": '{"名称": "猫粮"}'}],
        tool_call_id="c1",
    )
    text = format_result(spec, message)
    assert "猫粮" in text
    assert "\\u732b" not in text
    assert '"type": "text"' not in text
