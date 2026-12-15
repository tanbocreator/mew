import asyncio
from dataclasses import replace
from typing import Annotated

import httpx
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


# ── 评审修复的回归测试 ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_exception_group_transport_error_is_retried():
    """MCP 适配器把连接失败包在 ExceptionGroup 里，仍要识别为暂时性故障。"""
    attempts = 0

    @tool
    async def flaky_mcp(order_id: str) -> str:
        """MCP 传输抖动。"""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ExceptionGroup(
                "unhandled errors in a TaskGroup",
                [httpx.ConnectError("boom")],
            )
        return "ok"

    spec = spec_from_tool(flaky_mcp, source="mcp:test")
    outcome = await execute(
        _call("flaky_mcp", {"order_id": "1"}),
        conversation_id=1,
        max_retries=1,
        spec=spec,
    )
    assert outcome.ok is True and outcome.retries == 1
    assert attempts == 2


@pytest.mark.asyncio
async def test_exception_group_failure_reports_leaf_type():
    @tool
    async def bad_mcp(order_id: str) -> str:
        """MCP 连接失败。"""
        raise ExceptionGroup("unhandled", [httpx.ConnectError("boom")])

    spec = spec_from_tool(bad_mcp, source="mcp:test", permission="write")
    outcome = await execute(
        _call("bad_mcp", {"order_id": "1"}),
        conversation_id=1,
        allow_write=True,
        spec=spec,
    )
    assert outcome.ok is False and outcome.timed_out is False
    assert outcome.retries == 0
    assert "ConnectError" in outcome.content
    assert "ExceptionGroup" not in outcome.content


@pytest.mark.asyncio
async def test_exception_group_timeout_marks_timed_out():
    @tool
    async def timeout_mcp(order_id: str) -> str:
        """MCP 超时。"""
        raise ExceptionGroup("unhandled", [TimeoutError()])

    spec = spec_from_tool(timeout_mcp, source="mcp:test")
    outcome = await execute(
        _call("timeout_mcp", {"order_id": "1"}),
        conversation_id=1,
        max_retries=0,
        spec=spec,
    )
    assert outcome.ok is False and outcome.timed_out is True
    assert "超时" in outcome.content


@pytest.mark.asyncio
async def test_http_status_error_is_not_transient():
    request = httpx.Request("POST", "http://example.test/mcp")
    response = httpx.Response(400, request=request)

    @tool
    async def status_mcp(order_id: str) -> str:
        """MCP 返回 400。"""
        raise ExceptionGroup(
            "unhandled",
            [
                httpx.HTTPStatusError(
                    "bad request", request=request, response=response
                )
            ],
        )

    spec = spec_from_tool(status_mcp, source="mcp:test")
    outcome = await execute(
        _call("status_mcp", {"order_id": "1"}),
        conversation_id=1,
        max_retries=1,
        spec=spec,
    )
    assert outcome.ok is False and outcome.retries == 0
    assert "HTTPStatusError" in outcome.content


@pytest.mark.asyncio
async def test_malformed_schema_becomes_failure_not_crash():
    spec = replace(
        spec_from_tool(ok_tool, source="mcp:test"),
        parameters={"type": "nonsense"},
    )
    outcome = await execute(
        _call("ok_tool", {"text": "x"}), conversation_id=1, spec=spec
    )
    assert outcome.ok is False
    assert "参数定义" in outcome.content


@pytest.mark.asyncio
async def test_formatter_error_falls_back_to_raw_text():
    class RawMessageTool:
        name = "query_logistics"

        async def ainvoke(self, tool_call):
            return ToolMessage(
                content="raw-text",
                tool_call_id=tool_call["id"],
                artifact={"structured_content": {"traces": 123}},
            )

    spec = replace(
        spec_from_tool(ok_tool, source="mcp:logistics"),
        name="query_logistics",
        tool=RawMessageTool(),
    )
    outcome = await execute(
        _call("query_logistics", {"text": "x"}),
        conversation_id=1,
        spec=spec,
    )
    assert outcome.ok is True
    assert outcome.content == "raw-text"


def test_spec_from_tool_rejects_missing_schema():
    class NoSchemaTool:
        name = "no_schema_tool"
        description = "没有参数定义的工具"

    with pytest.raises(ValueError, match="参数定义"):
        spec_from_tool(NoSchemaTool(), source="builtin")
