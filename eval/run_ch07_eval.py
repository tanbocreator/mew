"""ch07 真实验收（真上游 + 真库 + 真 HTTP）。

运行：

    uv run python -m eval.run_ch07_eval --case budget
    uv run python -m eval.run_ch07_eval --case default-20   # 打真上游，会花钱
    uv run python -m eval.run_ch07_eval --case sidebar-api
    uv run python -m eval.run_ch07_eval --case full

覆盖：
1. budget：演示配置的预算数字 6104/4272/1831（ch08 重新校准后，零上游）；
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
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import select

from app.config import settings
from app.context.budget import compute_budget
from app.context.summary import SummaryTaskManager
from app.db import async_session_factory
from app.llm import get_chat_model
from app.main import app
from app.models import Conversation, ConversationSummary
from app.prompts.summary import SUMMARY_SYSTEM_PROMPT, render_summary_transcript
from app.prompts.workflow import AGENT_BUDGET_REPLY
from app.repositories.conversations import create_conversation
from app.repositories.messages import list_for_conversation
from app.tools.catalog import catalog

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

_DEMO_SCRIPT_BASE = [
    "订单 1001 的耳机能退吗？我上周买的，音质有问题，想走退款流程。",
    "订单 1001 的物流到哪了？",
    "我签收了，想退货，需要保留包装吗？",
    "订单 1001 退款的话运费谁出？",
    "订单 1001 的耳机是入耳式的，戴久了耳朵疼，能退吗？",
    "我的手机号是 13800001234，退款有进展请联系我。",
    "订单 1001 的退款大概多久能到账？",
    "订单 1001 的物流显示已签收，但我没收到，怎么回事？",
    "订单 1001 的耳机包装已经拆了，还能退吗？",
    "我想确认一下订单 1001 的退款政策，签收后几天内可以退？",
    "订单 1001 的耳机有质量问题，我想换货可以吗？",
    "订单 1001 的物流到哪了？怎么一直不更新？",
    "订单 1001 的退款可以退到原支付账户吗？",
    "订单 1001 的耳机颜色发错了，我想退货。",
    "订单 1001 的售后处理到哪一步了？",
    "订单 1001 的退款申请需要我寄回商品吗？",
    "订单 1001 的物流显示派送中，大概什么时候到？",
    "订单 1001 的耳机有杂音，能退吗？",
    "订单 1001 的退款需要多久审核？",
    "订单 1001 的物流为什么停在中转站？",
    "订单 1001 的耳机我想退货，运费谁承担？",
    "订单 1001 的退款金额是多少？",
    "订单 1001 的物流签收人不是我，怎么办？",
    "订单 1001 的耳机包装丢了还能退吗？",
    "订单 1001 的退款进度怎么查？",
    "订单 1001 的物流到哪个网点了？",
    "订单 1001 的耳机想换一个颜色，可以吗？",
    "订单 1001 的退款申请提交后还能取消吗？",
    "订单 1001 的物流一直显示已揽收，正常吗？",
    "订单 1001 的耳机质量问题，退款需要检测吗？",
    "订单 1001 的退款到账后会有通知吗？",
    "订单 1001 的物流能改地址吗？",
    "订单 1001 的耳机退款需要我提供购买凭证吗？",
    "订单 1001 的物流能放快递柜吗？",
    "订单 1001 的退款如果审核不通过怎么办？",
    "订单 1001 的耳机保修期是多久？",
    "订单 1001 的退款可以加急吗？",
    "订单 1001 的物流联系方式是多少？",
]

# 每轮带一段自然的口语补充，让层 1/层 2 在 20+ 轮内真的涨到演示预算；
# 同时把订单号、诉求、联系方式留在用户原话里，摘要才有事实可提炼。
_DEMO_DETAIL = (
    "补充一下：订单 1001 是上周购买的入耳式耳机，左耳有明显电流声，"
    "包装和发票都保留着，联系电话 13800001234，希望尽快按退款流程处理，"
    "如果需要寄回请把寄回地址、运费承担方式和预计到账时间一起告诉我。"
)
DEMO_SCRIPT = [f"{message}{_DEMO_DETAIL}" for message in _DEMO_SCRIPT_BASE]

CASES = (
    "budget",
    "default-20",
    "sidebar-api",
    "demo-cascade",
    "summary-quality",
    "nonblocking",
    "full",
)

LOG_FILE = Path("eval/results/ch07-eval.log")
CHECKPOINT_FILE = Path("data/checkpoints-ch07-eval.sqlite")
SUMMARY_SAMPLES = Path(__file__).resolve().parent / "ch07_summary_samples.jsonl"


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
    print("① 预算：演示配置 6104 / 4272 / 1831（ch08 重新校准）")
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
    check("history = 6104", budget.history_budget == 6104)
    check("layer1 = 4272", budget.layer1_budget == 4272)
    check("layer2 = 1831", budget.layer2_budget == 1831)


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
                    check(
                        f"第 {index} 轮不是预算兜底",
                        answer != AGENT_BUDGET_REPLY,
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


async def _wait_for_summary(
    conversation_id: int, timeout: float = 40
) -> tuple[Conversation | None, list[ConversationSummary]]:
    """等后台摘要落库；返回最后一次读到的 conv 与分段。"""
    deadline = time.monotonic() + timeout
    conv = None
    rows: list[ConversationSummary] = []
    while time.monotonic() < deadline:
        async with async_session_factory() as session:
            conv = await session.get(Conversation, conversation_id)
            rows = list(
                (
                    await session.scalars(
                        select(ConversationSummary)
                        .where(
                            ConversationSummary.conversation_id
                            == conversation_id
                        )
                        .order_by(ConversationSummary.seq)
                    )
                ).all()
            )
        if conv is not None and conv.summary and rows:
            return conv, rows
        await asyncio.sleep(1)
    return conv, rows


async def case_summary_quality() -> None:
    print("\n" + "=" * 60)
    print("④ 摘要质量：标注样例")
    print("=" * 60)

    samples = [
        json.loads(line)
        for line in SUMMARY_SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    check("样例 ≥ 3", len(samples) >= 3)

    model = get_chat_model()
    binder = getattr(model, "bind", None)
    bound = (
        binder(max_tokens=settings.summary_max_output_tokens)
        if binder is not None
        else model
    )

    for sample in samples:
        messages = [
            HumanMessage(item["content"])
            if item["role"] == "user"
            else AIMessage(item["content"])
            for item in sample["messages"]
        ]
        transcript = render_summary_transcript(messages)
        try:
            result = await bound.ainvoke(
                [
                    SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
                    HumanMessage(content=transcript),
                ]
            )
        except Exception as exc:  # noqa: BLE001 - 上游失败要计数
            FAILURES.append(f"{sample['id']} 摘要调用失败：{exc}")
            print(f"  ✗ {sample['id']} 调用失败：{exc}")
            continue
        summary = (getattr(result, "text", "") or "").strip()
        print(f"  {sample['id']}：{summary or '（空）'}")
        check(
            f"{sample['id']} 摘要非空",
            bool(summary),
        )
        for need in sample.get("must_include", []):
            check(f"{sample['id']} 含 {need!r}", need in summary)
        for bad in sample.get("must_not_include", []):
            check(f"{sample['id']} 不含 {bad!r}", bad not in summary)


async def case_demo_cascade() -> None:
    print("\n" + "=" * 60)
    print("⑤ 演示配置：层1降级 → 摘要触发 → 召回")
    print("=" * 60)

    old = _apply(DEMO_CONFIG)
    user_id = f"ch07-eval-demo-{int(time.time())}"
    session_id = f"ch07-eval-demo-{int(time.time())}"
    cid: int | None = None
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://ch07-eval",
                timeout=300,
            ) as client:
                for index, message in enumerate(DEMO_SCRIPT, start=1):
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
                        f"演示第 {index} 轮 200 + token + done",
                        "token" in names and names[-1] == "done",
                    )
                    check(
                        f"演示第 {index} 轮不是预算兜底",
                        answer != AGENT_BUDGET_REPLY,
                    )

                await app.state.write_queue.wait_writes(5)
                conv, rows = await _wait_for_summary(cid, timeout=40)

                scoped = [
                    line
                    for line in _log_text().splitlines()
                    if cid is not None and f"conversation={cid}" in line
                ]
                scoped_text = "\n".join(scoped)
                check("日志有 layer1_demote", "layer1_demote" in scoped_text)
                check("日志有 summary trigger", "summary trigger" in scoped_text)
                check("日志有 summary done 第N段", "summary done" in scoped_text)
                check(
                    "摘要投影含订单 1001",
                    bool(conv and conv.summary and "1001" in conv.summary),
                )
                check(
                    "分段表含订单 1001",
                    any("1001" in row.content for row in rows),
                )

                recall = await _chat(
                    client,
                    f"{session_id}-recall",
                    "订单 1001 最开始问的是什么问题？",
                    user_id=user_id,
                    conversation_id=cid,
                )
                if recall is None:
                    return
                _events, answer, _ = recall
                print(f"  召回回答：{answer[:160] or '（空）'}")
                check("召回回答含订单号 1001", "1001" in answer)
                check("召回回答含诉求关键词", "退" in answer or "售后" in answer)
    finally:
        _restore(old)


async def case_nonblocking() -> None:
    print("\n" + "=" * 60)
    print("⑥ 摘要触发不阻塞调用方（慢模型）")
    print("=" * 60)

    async with async_session_factory() as session:
        cid = await create_conversation(
            session, user_id=f"ch07-eval-nonblock-{int(time.time())}"
        )

    class SlowModel:
        def bind(self, **kwargs):
            return self

        async def ainvoke(self, messages):
            await asyncio.sleep(10)
            return AIMessage("摘要")

    manager = SummaryTaskManager(
        async_session_factory,
        lambda: SlowModel(),
        timeout=0.05,
        max_output_tokens=300,
        max_chars=400,
    )
    started = time.perf_counter()
    ok = manager.trigger(
        conversation_id=cid,
        messages=[HumanMessage("订单 1001 要退款")],
        from_msg_id=1,
        upto_msg_id=2,
        layer2_tokens=50,
        layer2_budget=10,
    )
    elapsed = time.perf_counter() - started
    check("trigger 立即返回", ok and elapsed < 0.5)
    await asyncio.sleep(0.1)
    await manager.drain()

    async with async_session_factory() as session:
        rows = await list_for_conversation(session, cid, 100)
    check("超时摘要不落库", rows == [])


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="full")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    _prepare_files()

    http_cases = {"default-20", "sidebar-api", "demo-cascade", "full"}
    if args.case in http_cases:
        try:
            await catalog.refresh()
        except Exception as exc:  # noqa: BLE001 - 下面按缺工具给清晰提示
            print(f"  刷新 MCP 工具失败：{exc}")
        if catalog.get("query_logistics") is None:
            print(
                "缺少 MCP 工具 query_logistics：请先启动 "
                "mcp_servers.logistics 与 mcp_servers.after_sales"
            )
            return 1

    if args.case in ("budget", "full"):
        await case_budget()
    if args.case in ("default-20", "full"):
        await case_default_20()
    if args.case in ("sidebar-api", "full"):
        await case_sidebar_api()
    if args.case in ("summary-quality", "full"):
        await case_summary_quality()
    if args.case in ("demo-cascade", "full"):
        await case_demo_cascade()
    if args.case in ("nonblocking", "full"):
        await case_nonblocking()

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
