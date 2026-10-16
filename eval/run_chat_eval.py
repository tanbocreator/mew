"""对话链路的真实验收（验收标准 1 与 2）。

- **验收 1（流式）**：逐 token 打印，并断言确实收到了**多个** chunk。
  只看"有输出"证明不了流式——一次性返回整段和逐字推送，打印出来长得一样。
- **验收 2（多轮续上下文）**：连发两轮，断言第二轮发给上游的消息列表里
  同时含有第一轮的 user 与 assistant 原文。

这里**复用 `rows_to_langchain` + `build_context`**（与 `app/routers/chat.py` 的
`_turn_dep` 同一份逻辑），而不是自己拼消息列表：自己拼的话，测的是脚本的拼法，
不是服务的拼法。

**本脚本不打库**（那是 `eval/run_tool_eval.py` 的活），所以消息行是就地攒的
`MessageRow`——形状与 `recent()` 读回来的完全一致，走的还原与裁剪是生产代码。
也因此 spec §8 那张变更表里"补 `user_id`"对本脚本**不适用**：它不经过 HTTP，
没有请求体。真要走 HTTP 的端到端验收在 Task 8 的 curl 与 Task 11 里。

运行方式：`uv run python -m eval.run_chat_eval`
"""

import asyncio
import sys
import time

from langchain_core.messages import HumanMessage

from app.config import settings
from app.llm import get_chat_model
from app.memory import build_context, rows_to_langchain
from app.prompts.customer_service import (
    DEFAULT_BRAND_NAME,
    DEFAULT_BUSINESS_SCOPE,
    render_system_message,
)
from app.repositories.messages import MessageRow

SESSION_ID = "eval-chat"
# 就地攒的行要有个 conversation_id 才构造得出来。这里没有库，随便给一个，
# 它不参与任何逻辑——`rows_to_langchain` 只按 role 分派。
CONVERSATION_ID = 0
FIRST = "我上周买的鞋子想退"
SECOND = "对，尺码不对"

# 冷启动（TLS 握手 + 上游排队）与逐 token 的间隔是两回事。首 token 超过
# 这个数只提醒、不判失败——网络抖动不该让验收变红。
FIRST_TOKEN_WARN_SECONDS = 8.0


async def _stream(model, messages) -> tuple[str, int, float]:
    """逐 token 打印，返回 (全文, chunk 数, 首 token 秒数)。"""
    parts: list[str] = []
    chunks = 0
    started = time.monotonic()
    first_at: float | None = None

    async for chunk in model.astream(messages):
        if not chunk.text:
            continue
        if first_at is None:
            first_at = time.monotonic() - started
        chunks += 1
        parts.append(chunk.text)
        print(chunk.text, end="", flush=True)

    print()
    return "".join(parts), chunks, first_at or 0.0


async def main() -> int:
    model = get_chat_model()
    system = render_system_message(
        brand_name=DEFAULT_BRAND_NAME, business_scope=DEFAULT_BUSINESS_SCOPE
    )
    # 本轮之前的所有消息行，形状与 recent() 读回来的完全一致
    rows: list[MessageRow] = []

    failures: list[str] = []

    def context_for(text: str):
        return build_context(
            rows_to_langchain(rows),
            text,
            system_prompt=system.content,
            budget=settings.context_token_budget,
            min_keep_turns=settings.min_keep_turns,
        )

    # ── 第一轮 ──
    print("=" * 56)
    print(f"第一轮  user: {FIRST}")
    print("=" * 56)
    print("客服：", end="", flush=True)
    reply, chunks, first_at = await _stream(model, context_for(FIRST))

    print(f"\nchunk 数 {chunks}，首 token {first_at:.2f}s")
    if chunks < 2:
        failures.append(f"验收 1：只收到 {chunks} 个 chunk，看不出流式")
    elif first_at > FIRST_TOKEN_WARN_SECONDS:
        print(f"  （提醒：首 token {first_at:.2f}s 偏慢，但不算失败）")

    rows += [
        MessageRow(CONVERSATION_ID, "user", FIRST, None, None),
        MessageRow(CONVERSATION_ID, "assistant", reply, None, None),
    ]

    # ── 第二轮：先验上下文，再问 ──
    print("\n" + "=" * 56)
    print(f"第二轮  user: {SECOND}")
    print("=" * 56)

    second_context = context_for(SECOND)
    contents = [m.content for m in second_context]
    print("发给上游的消息列表：")
    for m in second_context:
        label = {"system": "system", "human": "user", "ai": "assistant"}.get(m.type, m.type)
        preview = m.content if len(m.content) <= 40 else m.content[:40] + "…"
        print(f"  [{label}] {preview}")

    for label, text in (("第一轮 user", FIRST), ("第一轮 assistant", reply)):
        if text not in contents:
            failures.append(f"验收 2：第二轮上下文里没有{label}的原文 {text!r}")

    if second_context[-1] != HumanMessage(SECOND):
        failures.append("验收 2：上下文最后一条不是本轮 user 消息")

    print("\n客服：", end="", flush=True)
    _, chunks2, _ = await _stream(model, second_context)
    if chunks2 < 2:
        failures.append(f"验收 1：第二轮只收到 {chunks2} 个 chunk")

    print("\n" + "=" * 56)
    if failures:
        print("结论：不通过")
        for line in failures:
            print(f"  ✗ {line}")
        return 1

    print("结论：两条验收断言通过")
    print("注意：请人工确认第二轮的回复是不是**承接**了第一轮（引用了退货这件事），")
    print("      只断言上下文里出现了原文，证明不了模型真的用上了它。")
    return 0


if __name__ == "__main__":
    # Windows 控制台默认 GBK，不重配就打印不了 ✓/✗ 这类符号。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
