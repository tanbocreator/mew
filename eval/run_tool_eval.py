"""工具链的三条真实验收（spec §9.2）：打真实上游 + 真库，走真 HTTP。

和 ch01 的 `run_chat_eval.py` 的分工：那个验证"流式"与"多轮续上下文"，
直接在模型上调；这个**必须走 HTTP**——要验的东西里有两件只存在于 HTTP 那一层：

- SSE 事件序列（`tool_start` / `tool_end`），
- 消息真的落进了 `messages` 表（ch02 比 ch01 多出来的一层）。

跑的是**真应用**（`app.main:app`）的 lifespan：真写队列、真数据库引擎，
不另起 uvicorn——`httpx.ASGITransport` 不跑 lifespan，所以这里手动进
`app.router.lifespan_context`，其余与线上完全一致。

三条用例：

| # | 问题 | 期望 |
|---|---|---|
| ① | 订单 1001 的物流到哪了 | 调用订单/物流工具，回答基于工具数据 |
| ② | 退货政策是什么 | `query_faq` 命中种子数据并作答 |
| ③ | 支持货到付款吗 | **明确拒答**（`refused` 或 `not_found`；种子库刻意没有这一条） |

⚠️ **别假设 `tool_start` 之前必有 `token`**：2026-10-15 真机 4 次采样，3 次模型
先说了半句前言、1 次一个 token 都不吐。前言是非确定的，脚本不能依赖它。

⚠️ **③ 原先问的是「邮费是多少」，跑出来被换掉了**：模型没有调工具，而是反问
"您是问某笔订单的运费，还是退换货的运费规则"——这是**合理**的澄清，但它让这条
用例验证不到"查不到"那条路，等于把验收让给了模型的措辞偏好。改成一句无可追问的
政策问题。查不到时**落库只有 user + 最终回答两条**（用户 2026-10-19 的规矩）。

⚠️ **落库的条数按"没找到不落库"分两种**（用户 2026-10-19 的规矩）：
①② 是四条（user / assistant(tool_calls) / tool / assistant），
③ 是两条（user / assistant）——ch04 起 `refused` 与 `not_found` 同样不写
那一对工具轨迹。

运行方式：`uv run python -m eval.run_tool_eval`（**打真上游 + 真库，会花钱**）
"""

import asyncio
import json
import sys
import time

import httpx
from sqlalchemy import select

from app.db import async_session_factory
from app.main import app
from app.memory import get_session_store
from app.models import Message
from app.tools.catalog import catalog

_LOGISTICS_STATUS = {
    "PICKED_UP": "已揽收",
    "SORTING": "到达分拣中心",
    "IN_TRANSIT": "运输中",
    "DELIVERING": "派送中",
    "SIGNED": "已签收",
}

CASES = [
    {
        "name": "① 订单 1001 的物流到哪了",
        "message": "订单 1001 的物流到哪了",
        "order_id": "1001",  # 物流/订单工具都能用这个号取到可复算的结果
        "expect_tools": {"query_order", "query_logistics"},
        "expect_not_found": False,
        "answer_checks": "基于工具数据",
    },
    {
        "name": "② 退货政策是什么",
        "message": "退货政策是什么",
        "expect_tools": {"query_faq"},
        "expect_not_found": False,
        "expect_retrieval_stage": True,
        "answer_checks": "命中种子数据",
    },
    {
        "name": "③ 支持货到付款吗",
        "message": "支持货到付款吗",
        "expect_tools": {"query_faq"},
        "expect_not_found": True,
        "expect_retrieval_stage": True,
        "answer_checks": "如实说没查到",
    },
]

# 查不到时的说法。模型每次措辞都不同，只认"没查到"这一类意思。
MISS_WORDS = ["没有找到", "没找到", "查不到", "没查到", "暂时没有", "暂无", "人工", "稍后再试"]

failures: list[str] = []


def check(label: str, cond: bool) -> None:
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        failures.append(label)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """把 SSE 原文解成 `[(event, data), ...]`。

    自己写而不是复用 `tests/conftest.py` 的：`eval/` 与 `tests/` 不共用代码
    路径是刻意的（单测不打上游、评估打真上游，混在一起会让单测变慢变贵）。
    """
    events: list[tuple[str, dict]] = []
    name = None
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line[len("event: "):]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[len("data: "):])))
    return events


def _stage_nodes(events: list[tuple[str, dict]]) -> list[str]:
    return [data.get("node") for name, data in events if name == "stage"]


def _tracks_are_paired(rows: list[Message]) -> bool:
    """所有 tool 行都能对上某个 assistant 的 tool_call id，且没有悬空调用。"""
    pending: set[str] = set()
    for row in rows:
        if row.role == "assistant" and row.tool_calls:
            pending.update(call["id"] for call in row.tool_calls)
        elif row.role == "tool":
            if row.tool_call_id not in pending:
                return False
            pending.discard(row.tool_call_id)
    return not pending


async def _tool_ground_truth(tool_name: str, order_id: str) -> str:
    """本地跑一遍同一个工具，拿到"服务端刚才喂给模型的是什么"。

    mock 工具是确定性的，所以这一步得到的就是模型看到的那份数据。
    回答里至少得出现其中一个字段，才能说"基于工具数据"而不是背课文的巧合。
    ch08 起 query_logistics 是 MCP 工具，结果是文本块 JSON；把内部
    status_code 归一成中文，供「回答命中状态/单号」断言复用。
    """
    spec = catalog.get(tool_name)
    if spec is None:
        return "{}"
    message = await spec.tool.ainvoke(
        {
            "name": tool_name,
            "args": {"order_id": order_id},
            "id": "ground-truth",
            "type": "tool_call",
        }
    )
    if isinstance(message.content, str):
        return message.content
    data = json.loads(message.content[0]["text"])
    if "traces" in data:
        data["traces"] = [
            {
                "status": _LOGISTICS_STATUS.get(
                    trace.get("status_code"), trace.get("status_code")
                )
            }
            for trace in data["traces"]
        ]
    return json.dumps(data, ensure_ascii=False)


async def _rows_for(conversation_id: int) -> list[Message]:
    async with async_session_factory() as session:
        return list(
            await session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.id)
            )
        )


async def main() -> int:
    store = get_session_store()
    stamp = int(time.time())

    async with app.router.lifespan_context(app):
        if catalog.get("query_logistics") is None:
            print(
                "缺少 MCP 工具 query_logistics：请先启动 "
                "mcp_servers.logistics 与 mcp_servers.after_sales"
            )
            return 1
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://eval", timeout=120
        ) as client:
            results = []
            for index, case in enumerate(CASES, start=1):
                session_id = f"eval-tool-{stamp}-{index}"
                print("\n" + "=" * 60)
                print(case["name"])
                print("=" * 60)
                print(f"用户：{case['message']}")

                resp = await client.post(
                    "/api/chat",
                    json={
                        "session_id": session_id,
                        "user_id": "eval-user",
                        "message": case["message"],
                    },
                )
                if resp.status_code != 200:
                    # 503 最常见：数据库连不上。直接说清楚，别让它看起来像断言失败。
                    print(f"  请求被拒绝（{resp.status_code}）：{resp.text[:200]}")
                    failures.append(f"{case['name']}：HTTP {resp.status_code}")
                    results.append((case, None, None, session_id))
                    continue

                events = parse_sse(resp.text)
                seq = [e for e, _ in events]
                answer = "".join(d["text"] for e, d in events if e == "token")
                starts = [d for e, d in events if e == "tool_start"]
                ends = [d for e, d in events if e == "tool_end"]

                print(f"事件序列：{seq}")
                print(f"客服：{answer or '（空）'}")

                stages = _stage_nodes(events)
                if case.get("expect_retrieval_stage"):
                    # ch06：退货政策走退款子流程的 retrieve_policy；商品咨询仍走
                    # retrieve_knowledge。两种都算「强制检索走到了」。
                    check(
                        "走到强制检索节点（retrieve_knowledge / retrieve_policy / query_faq）",
                        "retrieve_knowledge" in stages
                        or "retrieve_policy" in stages
                        or any(s["name"] == "query_faq" for s in starts),
                    )
                else:
                    check("事件流里有 tool_start", bool(starts))
                    check("事件流里有 tool_end", bool(ends))

                check("正常结束（有 done、没有 error）", "done" in seq and "error" not in seq)
                if starts:
                    check(
                        f"调用的工具在预期集合内（实际 {[s['name'] for s in starts]}）",
                        {s["name"] for s in starts} <= case["expect_tools"],
                    )
                    if ends and not case["expect_not_found"]:
                        check(
                            "tool_end 没有标记 not_found / refused",
                            ends[0]["not_found"] is False
                            and not ends[0].get("refused", False),
                        )
                check("回答非空", bool(answer.strip()))

                results.append((case, starts, answer, session_id))

            # 写队列是异步的：断言前必须收敛到"已入队的都落库了"。
            # drain() 是终止性的，这里在收尾处调用正好。
            await app.state.write_queue.drain()

            # ── 回答内容与落库 ──
            for case, starts, answer, session_id in results:
                if starts is None:
                    continue
                print("\n" + "-" * 60)
                print(f"{case['name']} —— 回答与落库")

                if case.get("order_id") and starts:
                    truth = await _tool_ground_truth(starts[0]["name"], case["order_id"])
                    fields = [
                        value
                        for key, value in json.loads(truth).items()
                        if key in ("status", "tracking_no") and isinstance(value, str)
                    ]
                    print(f"工具真实返回：{truth[:160]}")
                    check(
                        "回答基于工具返回的数据（命中状态/单号）",
                        any(field in answer for field in fields),
                    )
                elif case["expect_not_found"]:
                    check(
                        "回答如实说没查到",
                        any(word in answer for word in MISS_WORDS),
                    )
                else:
                    check("回答里出现种子 FAQ 的关键内容", "退货" in answer and ("7" in answer or "七" in answer))

                conversation_id = store.get(session_id)
                check("会话映射已建立（session → conversation）", conversation_id is not None)
                if conversation_id is None:
                    continue
                rows = await _rows_for(conversation_id)
                roles = [row.role for row in rows]
                print(f"落库 {len(rows)} 条：{roles}")

                if case["expect_not_found"]:
                    # 2026-10-19 的规矩：没找到/拒答的那一对工具轨迹不落库
                    check("没找到：只落 user + 最终回答", roles == ["user", "assistant"])
                    if len(rows) == 2:
                        check("最终回答那一行不带 tool_calls", rows[1].tool_calls is None)
                        check("user 消息原文落库", rows[0].content == case["message"])
                else:
                    # ch05 允许多步 Agent：落库不再固定 4 条，只要求
                    # user 开头、assistant 结尾、每个 tool 行都能对上一个 call。
                    check(
                        "落库以 user 开头、assistant 结尾",
                        roles[0] == "user" and roles[-1] == "assistant",
                    )
                    check("工具轨迹成对（无悬空 tool_call）", _tracks_are_paired(rows))
                    check("至少 user + 最终回答", len(rows) >= 2)
                    check("最终回答那一行不带 tool_calls", rows[-1].tool_calls is None)
                    check("user 消息原文落库", rows[0].content == case["message"])

    print("\n" + "=" * 60)
    if failures:
        print(f"结论：不通过（{len(failures)} 条）")
        for line in failures:
            print(f"  ✗ {line}")
        return 1
    print("结论：三条验收全部通过")
    return 0


if __name__ == "__main__":
    # Windows 控制台默认 GBK，不重配就打印不了 ✓/✗ 这类符号。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
