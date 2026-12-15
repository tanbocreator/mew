"""ch08 真实验收（真上游 + 真库 + 真 HTTP，部分 case 会花钱）。

运行：

    uv run python -m eval.run_ch08_eval --case register
    uv run python -m eval.run_ch08_eval --case mcp-logistics
    uv run python -m eval.run_ch08_eval --case mcp-after-sales
    uv run python -m eval.run_ch08_eval --case mcp-refresh
    uv run python -m eval.run_ch08_eval                    # 全部

前置：
- 两个业务 MCP Server 在跑（`uv run python -m mcp_servers.logistics` /
  `uv run python -m mcp_servers.after_sales`）；
- MySQL 可达且已跑 `sql/05_schema.sql`；
- 真上游 LLM 已配置（`.env`）；
- 涉及知识类/售后子流程的问题需要 Ollama（以及 Milvus）。

检查点用独立的 `data/checkpoints-ch08-eval.sqlite`，每次跑前删掉。
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.agent.deps import AgentDeps
from app.agent.react import run_react_loop
from app.config import settings
from app.main import app
from app.tools import audit as audit_mod
from app.tools.builtins import register_builtins
from app.tools.catalog import catalog
from app.tools.mcp_client import set_mcp_client_for_tests
from app.tools.registry import register_tool, reset_registry_for_tests

FAILURES: list[str] = []
EXTRA_PORT = 9199


def check(label: str, cond: bool) -> None:
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        FAILURES.append(label)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    name = None
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line[len("event: ") :]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[len("data: ") :])))
    return events


async def chat(client, session_id: str, message: str):
    resp = await client.post(
        "/api/chat",
        json={
            "session_id": session_id,
            "user_id": "ch08-eval",
            "message": message,
        },
    )
    if resp.status_code != 200:
        print(f"  请求被拒绝（{resp.status_code}）：{resp.text[:300]}")
        FAILURES.append(f"HTTP {resp.status_code}: {message}")
        return None
    events = parse_sse(resp.text)
    answer = "".join(
        data["text"] for name, data in events if name == "token"
    )
    tools = [
        data.get("name") for name, data in events if name == "tool_start"
    ]
    print(f"  工具：{tools}")
    print(f"  客服：{answer or '（空）'}")
    return events, answer, tools


# ── ① 注册即用（零上游）────────────────────────────────────────────────


class ScriptedModel:
    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.bindings: list[list] = []

    def bind_tools(self, tools, **kwargs):
        self.bindings.append(list(tools))
        return self

    async def astream(self, messages, **kwargs):
        for chunk in self.scripts.pop(0):
            yield chunk


def _call_chunks(name: str, args_json: str, call_id: str):
    pieces = [args_json[i : i + 4] for i in range(0, len(args_json), 4)]
    chunks = [
        AIMessageChunk(
            content="",
            tool_call_chunks=[
                {
                    "name": name,
                    "args": pieces[0],
                    "id": call_id,
                    "index": 0,
                    "type": "tool_call_chunk",
                }
            ],
        )
    ]
    for piece in pieces[1:]:
        chunks.append(
            AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": None,
                        "args": piece,
                        "id": None,
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        )
    return chunks


def _text_chunks(text: str):
    return [AIMessageChunk(content=text)]


def _deps_for(model) -> AgentDeps:
    async def unused(*args, **kwargs):
        raise AssertionError("register case 不应调用图依赖")

    return AgentDeps(
        model=model,
        understand_query=unused,
        classify_intent=unused,
        expand_queries=unused,
        retrieve=unused,
        retrieve_multi=unused,
        assess=unused,
        record_low_confidence=unused,
    )


async def case_register() -> None:
    print("\n" + "=" * 60)
    print("① 注册：新写一个工具，只做注册动作，Agent 就能用上")
    print("=" * 60)

    @tool
    def query_order_tag(order_id: str) -> str:
        """查询订单的用户标签（如「加急」「会员」）。"""
        return f"订单 {order_id} 的标签：加急"

    reset_registry_for_tests()
    register_builtins()
    register_tool(query_order_tag)
    catalog.reset_for_tests()

    original_audit = audit_mod.record_tool_audit

    async def noop_audit(**kwargs):
        return None

    audit_mod.record_tool_audit = noop_audit
    try:
        check("新工具已登记进 catalog", catalog.get("query_order_tag") is not None)
        model = ScriptedModel(
            [
                _call_chunks(
                    "query_order_tag", '{"order_id": "1001"}', "c1"
                ),
                _text_chunks("订单 1001 的标签是加急。"),
            ]
        )
        events: list[dict] = []
        state = {
            "messages": [HumanMessage("查一下订单 1001 的标签")],
            "user_message": "查一下订单 1001 的标签",
            "turn_id": "ch08-register",
            "conversation_id": 0,
            "tool_snapshot": catalog.snapshot(),
        }
        result = await run_react_loop(
            _deps_for(model), state, events.append
        )
        starts = [
            event.get("name")
            for event in events
            if event.get("type") == "tool_start"
        ]
        check("Agent 调用了新工具", starts == ["query_order_tag"])
        check("回复包含工具结果", "加急" in result["reply"])
        tool_messages = [
            m for m in result["messages"] if isinstance(m, ToolMessage)
        ]
        check(
            "工具结果已回灌",
            any("加急" in m.content for m in tool_messages),
        )
    finally:
        audit_mod.record_tool_audit = original_audit
        reset_registry_for_tests()
        register_builtins()
        catalog.reset_for_tests()


# ── ② 两个 MCP Server（真 HTTP + 真模型）────────────────────────────────


async def case_mcp_logistics(client) -> None:
    print("\n" + "=" * 60)
    print("② 物流 MCP：问物流轨迹，Agent 通过 MCP 查到数据")
    print("=" * 60)

    result = await chat(client, "ch08-logistics", "订单 1001 的物流到哪了")
    if result is None:
        return
    _, answer, tools = result
    check("调用了 MCP query_logistics", "query_logistics" in tools)
    check(
        "回答包含轨迹状态",
        any(
            word in answer
            for word in ("已揽收", "到达分拣中心", "运输中", "派送中", "已签收")
        ),
    )
    check("回答未说查不到", "查不到" not in answer)


async def case_mcp_after_sales() -> None:
    print("\n" + "=" * 60)
    print("③ 售后 MCP：真实 Server 发现 + Agent 循环调用在保/退货进度")
    print("=" * 60)

    # 售后/退货问题走意图路由会进退款子流程，需要 RAG（Milvus + Ollama）。
    # 本 case 用脚本模型直接驱动 Agent 循环，只验 MCP 发现、调用与格式化；
    # 真模型 + RAG 的完整对话留给环境具备时的手工验收。
    await catalog.refresh()
    warranty_spec = catalog.get("query_warranty")
    return_spec = catalog.get("query_return_progress")
    check(
        "catalog 发现 query_warranty（mcp:after_sales）",
        warranty_spec is not None
        and warranty_spec.source == "mcp:after_sales",
    )
    check(
        "catalog 发现 query_return_progress（mcp:after_sales）",
        return_spec is not None
        and return_spec.source == "mcp:after_sales",
    )
    if warranty_spec is None or return_spec is None:
        print("  请先启动 mcp_servers.after_sales")
        return

    original_audit = audit_mod.record_tool_audit

    async def noop_audit(**kwargs):
        return None

    audit_mod.record_tool_audit = noop_audit
    try:
        model = ScriptedModel(
            [
                _call_chunks(
                    "query_warranty", '{"order_id": "1001"}', "c1"
                ),
                _call_chunks(
                    "query_return_progress", '{"order_id": "1001"}', "c2"
                ),
                _text_chunks("在保状态和退货进度都查到了。"),
            ]
        )
        events: list[dict] = []
        state = {
            "messages": [HumanMessage("查订单 1001 的在保和退货进度")],
            "user_message": "查订单 1001 的在保和退货进度",
            "turn_id": "ch08-after-sales",
            "conversation_id": 0,
            "tool_snapshot": catalog.snapshot(),
        }
        result = await run_react_loop(
            _deps_for(model), state, events.append
        )
        starts = [
            event.get("name")
            for event in events
            if event.get("type") == "tool_start"
        ]
        check(
            "Agent 调用了两个售后 MCP 工具",
            starts == ["query_warranty", "query_return_progress"],
        )
        tool_texts = [
            m.content
            for m in result["messages"]
            if isinstance(m, ToolMessage)
        ]
        check(
            "保修结果含中文结论",
            any(
                "在保状态" in text and ("在保" in text or "过保" in text)
                for text in tool_texts
            ),
        )
        check(
            "退货结果含中文阶段",
            any(
                "退货单" in text
                and any(
                    word in text
                    for word in ("已申请", "审核中", "已收货", "退款中", "已完成")
                )
                for text in tool_texts
            ),
        )
    finally:
        audit_mod.record_tool_audit = original_audit
        catalog.reset_for_tests()


# ── ④ Server 重启加工具，客服不重启 ────────────────────────────────────


async def _start_extra_server(port: int, *, extra: bool):
    env = os.environ.copy()
    if extra:
        env["EXTRA_TOOL"] = "1"
    else:
        env.pop("EXTRA_TOOL", None)
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "eval._mcp_extra_server",
        "--port",
        str(port),
        env=env,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )


async def _wait_for_tool(name: str, timeout: float = 20.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        catalog._last_refresh = 0.0  # 绕过 0.5s 合流，立刻再发现
        await catalog.refresh()
        if catalog.get(name) is not None:
            return True
        await asyncio.sleep(0.6)
    return False


async def case_mcp_refresh() -> None:
    print("\n" + "=" * 60)
    print("④ Server 侧新加工具、只重启该 Server，客服不重启也发现")
    print("=" * 60)

    url = f"http://127.0.0.1:{EXTRA_PORT}/mcp"
    client = MultiServerMCPClient(
        {
            "logistics": {"transport": "streamable_http", "url": url},
            "after_sales": {"transport": "streamable_http", "url": url},
        },
        handle_tool_errors=False,
        tool_name_prefix=False,
    )
    set_mcp_client_for_tests(client)
    catalog.reset_for_tests()
    proc = None
    try:
        proc = await _start_extra_server(EXTRA_PORT, extra=False)
        first_ok = await _wait_for_tool("query_delivery_eta")
        check("第一次刷新发现 query_delivery_eta", first_ok)
        check("此时没有 v2 工具", catalog.get("query_delivery_eta_v2") is None)
        pid1 = proc.pid
        proc.terminate()
        await proc.wait()
        proc = None
        await asyncio.sleep(0.5)

        proc = await _start_extra_server(EXTRA_PORT, extra=True)
        second_ok = await _wait_for_tool("query_delivery_eta_v2")
        check(
            "重启 Server 后刷新发现新工具 query_delivery_eta_v2",
            second_ok,
        )
        check("Server 确实换了进程（客服进程没重启）", proc.pid != pid1)
        check("内置工具仍在清单里", catalog.get("query_order") is not None)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                await proc.wait()
            except Exception:
                pass
        set_mcp_client_for_tests(None)
        catalog.reset_for_tests()


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=[
            "register",
            "mcp-logistics",
            "mcp-after-sales",
            "mcp-refresh",
            "full",
        ],
        default="full",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    settings.checkpoint_db_path = "data/checkpoints-ch08-eval.sqlite"
    Path(settings.checkpoint_db_path).unlink(missing_ok=True)
    Path(settings.checkpoint_db_path).parent.mkdir(
        parents=True, exist_ok=True
    )

    if args.case in ("register", "full"):
        await case_register()
    if args.case in ("mcp-refresh", "full"):
        await case_mcp_refresh()
    if args.case in ("mcp-after-sales", "full"):
        await case_mcp_after_sales()

    if args.case in ("mcp-logistics", "full"):
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://ch08-eval",
                timeout=180,
            ) as client:
                if catalog.get("query_logistics") is None:
                    print(
                        "  缺少 MCP 工具：请先启动 mcp_servers.logistics 与 "
                        "mcp_servers.after_sales"
                    )
                    FAILURES.append("MCP servers not running")
                else:
                    await case_mcp_logistics(client)

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"结论：不通过（{len(FAILURES)} 条）")
        for line in FAILURES:
            print(f"  ✗ {line}")
        return 1
    print(f"结论：ch08 验收通过（case={args.case}）")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
