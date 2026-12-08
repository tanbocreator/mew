"""ch07 真实验收（真上游 + 真库 + 真 HTTP）。

运行：

    uv run python -m eval.run_ch07_eval --case budget
    uv run python -m eval.run_ch07_eval --case default-20   # 打真上游，会花钱
    uv run python -m eval.run_ch07_eval --case sidebar-api
    uv run python -m eval.run_ch07_eval --case full

覆盖：
1. budget：演示配置的预算数字 5650/3954/1695（零上游）；
2. default-20：默认窗口聊 20+ 轮，全部 200，无降级/摘要/硬溢出；
3. sidebar-api：两个会话的列表/历史/越权 404。

检查点用独立 `data/checkpoints-ch07-eval.sqlite`，每次跑前删除；日志写
`eval/results/ch07-eval.log`（gitignored），case 读它并按 conversation 过滤。
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

from app.config import settings
from app.context.budget import compute_budget
from app.main import app

FAILURES: list[str] = []

DEMO_CONFIG = {
    "model_context_window": 18000,
    "max_output_tokens": 2000,
    "max_user_input_tokens": 2000,
    "agent_max_steps": 3,
    "tool_result_max_tokens": 1200,
    "rerank_top_k": 5,
}

DEFAULT_CONFIG = {
    "model_context_window": 131072,
    "max_output_tokens": 2000,
    "max_user_input_tokens": 2000,
    "agent_max_steps": 5,
    "tool_result_max_tokens": 1200,
    "rerank_top_k": 0,
    "rag_rerank_top_n": 10,
    "context_keep_turns": 60,
    "context_turn_tokens": 1000,
}

DEFAULT_SCRIPT = [
    "你好",
    "订单 1001 的物流到哪了",
    "邮费怎么算",
    "退货政策是什么",
    "订单 1002 是什么状态",
    "耳机坏了能修吗",
    "这款猫粮有 5kg 装吗",
    "我要改收货地址",
    "支持七天无理由吗",
    "快递一直没更新",
    "发票怎么开",
    "订单 1003 的金额是多少",
    "退款一般多久到账",
    "你们发货用什么快递",
    "商品有质量问题是换还是修",
    "今天天气怎么样",
    "订单 1004 什么时候发货",
    "满多少包邮",
    "可以取消订单吗",
    "售后电话是多少",
    "订单 1005 的物流",
    "优惠券怎么用",
    "耳机支持快充吗",
    "我要投诉",
]

CASES = ("budget", "default-20", "sidebar-api", "full")

LOG_FILE = Path("eval/results/ch07-eval.log")
CHECKPOINT_FILE = Path("data/checkpoints-ch07-eval.sqlite")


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


def _apply(values: dict) -> dict:
    old = {key: getattr(settings, key) for key in values}
    for key, value in values.items():
        setattr(settings, key, value)
    return old


def _restore(old: dict) -> None:
    for key, value in old.items():
        setattr(settings, key, value)


def _prepare_files() -> None:
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.unlink(missing_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOG_FILE.unlink(missing_ok=True)
    settings.checkpoint_db_path = str(CHECKPOINT_FILE)
    settings.log_file = str(LOG_FILE)


def _log_text() -> str:
    try:
        return LOG_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


async def _chat(
    client: httpx.AsyncClient,
    session_id: str,
    message: str,
    *,
    user_id: str,
    conversation_id: int | None = None,
) -> tuple[list[tuple[str, dict]], str, int | None] | None:
    body = {
        "session_id": session_id,
        "user_id": user_id,
        "message": message,
    }
    if conversation_id is not None:
        body["conversation_id"] = conversation_id
    resp = await client.post("/api/chat", json=body)
    if resp.status_code != 200:
        print(f"  请求被拒绝（{resp.status_code}）：{resp.text[:300]}")
        FAILURES.append(f"HTTP {resp.status_code}: {message}")
        return None
    events = parse_sse(resp.text)
    answer = "".join(
        data.get("text", "") for name, data in events if name == "token"
    )
    cid = next(
        (
            data.get("conversation_id")
            for name, data in events
            if name == "done"
        ),
        None,
    )
    return events, answer, cid


async def case_budget() -> None:
    print("\n" + "=" * 60)
    print("① 预算：演示配置 5650 / 3954 / 1695")
    print("=" * 60)

    old = _apply(DEMO_CONFIG)
    try:
        budget = compute_budget()
    finally:
        _restore(old)

    print(
        f"  window_available={budget.window_available} "
        f"history={budget.history_budget} "
        f"layer1={budget.layer1_budget} layer2={budget.layer2_budget}"
    )
    check("history = 5650", budget.history_budget == 5650)
    check("layer1 = 3954", budget.layer1_budget == 3954)
    check("layer2 = 1695", budget.layer2_budget == 1695)


async def case_default_20() -> None:
    print("\n" + "=" * 60)
    print("② 默认窗口 20+ 轮：无降级/摘要/硬溢出")
    print("=" * 60)

    old = _apply(DEFAULT_CONFIG)
    user_id = f"ch07-eval-{int(time.time())}"
    session_id = f"ch07-eval-default-{int(time.time())}"
    cid: int | None = None
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://ch07-eval",
                timeout=240,
            ) as client:
                for index, message in enumerate(DEFAULT_SCRIPT, start=1):
                    result = await _chat(
                        client,
                        session_id,
                        message,
                        user_id=user_id,
                        conversation_id=cid,
                    )
                    if result is None:
                        return
                    events, answer, new_cid = result
                    cid = cid or new_cid
                    names = [name for name, _ in events]
                    check(
                        f"第 {index} 轮 200 + token + done",
                        "token" in names and names[-1] == "done",
                    )
                    if index <= 3 or index == len(DEFAULT_SCRIPT):
                        print(f"  第 {index} 轮客服：{answer[:80] or '（空）'}")

                await app.state.write_queue.wait_writes(3)
    finally:
        _restore(old)

    text = _log_text()
    scoped = [
        line
        for line in text.splitlines()
        if cid is not None and f"conversation={cid}" in line
    ]
    scoped_text = "\n".join(scoped)
    check("日志无 layer1_demote", "layer1_demote" not in scoped_text)
    check("日志无 summary trigger", "summary trigger" not in scoped_text)
    check("日志无 context_hard_trim", "context_hard_trim" not in scoped_text)
    check("日志有 history_ctx", "history_ctx" in scoped_text)
    check("日志有 model_ctx", "model_ctx" in scoped_text)


async def case_sidebar_api() -> None:
    print("\n" + "=" * 60)
    print("③ 侧栏接口：列表 / 历史 / 越权")
    print("=" * 60)

    old = _apply(DEFAULT_CONFIG)
    user_id = f"ch07-eval-sidebar-{int(time.time())}"
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://ch07-eval",
                timeout=240,
            ) as client:
                first = await _chat(
                    client,
                    "sidebar-a",
                    "订单 1001 的物流到哪了",
                    user_id=user_id,
                )
                second = await _chat(
                    client,
                    "sidebar-b",
                    "订单 1002 的物流到哪了",
                    user_id=user_id,
                )
                if first is None or second is None:
                    return
                cid_a = first[2]
                cid_b = second[2]
                await app.state.write_queue.wait_writes(3)

                listing = await client.get(
                    "/api/conversations", params={"user_id": user_id}
                )
                check("列表 200", listing.status_code == 200)
                items = listing.json().get("items", [])
                check("列表有两个会话", len(items) == 2)
                if len(items) >= 2:
                    check(
                        "新会话在前",
                        items[0]["id"] == cid_b and items[1]["id"] == cid_a,
                    )
                    check(
                        "preview 是首问",
                        items[0]["preview"] == "订单 1002 的物流到哪了",
                    )
                    check("未摘要", items[0]["summarized"] is False)

                history = await client.get(
                    f"/api/conversations/{cid_a}/messages",
                    params={"user_id": user_id},
                )
                check("历史 200", history.status_code == 200)
                rows = history.json().get("items", [])
                roles = [row["role"] for row in rows]
                check(
                    "历史含 user/assistant 且 id 正序",
                    roles[:1] == ["user"]
                    and "assistant" in roles
                    and [row["id"] for row in rows]
                    == sorted(row["id"] for row in rows),
                )

                forbidden = await client.get(
                    f"/api/conversations/{cid_a}/messages",
                    params={"user_id": "someone-else"},
                )
                check("越权历史 404", forbidden.status_code == 404)
    finally:
        _restore(old)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="full")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    _prepare_files()

    if args.case in ("budget", "full"):
        await case_budget()
    if args.case in ("default-20", "full"):
        await case_default_20()
    if args.case in ("sidebar-api", "full"):
        await case_sidebar_api()

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"结论：不通过（{len(FAILURES)} 条）")
        for line in FAILURES:
            print(f"  ✗ {line}")
        return 1
    print(f"结论：ch07 验收通过（case={args.case}）")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
