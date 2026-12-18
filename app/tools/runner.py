"""工具执行的结果类型与兼容壳（ch08 spec §6）。

ch08 起真正的执行在 `app/tools/engine.py`：统一校验、权限、超时重试与
格式化。本文件保留三样东西：

- `ToolOutcome` / `ToolNotFound` / `ToolRefusal` 的语义（失败也是要回灌
  的内容；查不到 ≠ 故障；有候选但证据不足是第三种确定结果）；
- 会话/引用两个 contextvar（它们不能进工具签名，否则会变成模型要填的
  参数）；
- `run_tool` 兼容壳：`app/routers/actions.py` 的按钮建单 / 退款（点按钮 =
  用户确认）与旧脚本、既有测试仍走它，内部转调
  `engine.execute(..., allow_write=True)`。

`run_tool` 里 `allow_write=True` 是刻意的：真正的写权限门在 Agent 循环与
`confirm_ticket` 节点（ch08 §9）；这条壳只服务「用户已经确认」的入口。
"""

import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool
from pydantic import ValidationError

# 当前会话 id。`create_ticket` 要拿它建工单、把会话置「已转人工」，
# 但它**不能进工具签名**——进了就会出现在 JSON Schema 里，模型会开始给它编值。
# contextvar 而不是模块级全局：同一进程里并发处理多个会话，全局变量会被
# 后一个请求覆盖掉前一个，而那正是"工单挂到了别人会话上"。
current_conversation_id: ContextVar[int | None] = ContextVar(
    "current_conversation_id", default=None
)


def set_current_conversation(conversation_id: int) -> Token:
    """设置当前会话，返回的 token 用来在 finally 里还原。"""
    return current_conversation_id.set(conversation_id)


@dataclass
class TurnArtifacts:
    """一轮对话里工具留下的、不属于文本结果的副产物。

    引用快照必须在工具返回前就抓稳：回答开始后再去查库，断连或写队列
    丢弃时就会丢引用。ContextVar 让它不进工具签名，也不污染 `rag/`。
    """

    citations: list = field(default_factory=list)
    # ch09：本轮 query_faq 检索到的 Top 片段快照（👎 回捞用）。
    retrieval_snapshot: list[dict] | None = None


current_turn_artifacts: ContextVar[TurnArtifacts | None] = ContextVar(
    "current_turn_artifacts", default=None
)


class ToolNotFound(Exception):
    """工具**查了、但没有结果**（比如 `query_faq` 一条都没命中）。

    由工具自己抛，引擎把它翻成 `not_found=True` 的正常结果——**不是失败**：
    回灌给模型的语气是"库里确实没有"，不是"工具出故障了"。必须被引擎在
    `except Exception` 之前接住，否则会被当成可重试的故障。
    """


class ToolRefusal(Exception):
    """工具查到了候选，但证据不足，明确拒答。

    与 `ToolNotFound` 的区别：不是「没有」，而是「有但不够可靠」。
    与普通故障的区别：这是**确定的结果**，不重试、不渲染成故障，引擎把它
    翻成 `ok=True, refused=True`。
    """


@dataclass(frozen=True)
class ToolOutcome:
    """一次工具执行的结果，成功失败都长这样（失败也是要回灌的内容）。"""

    tool_call_id: str
    name: str
    ok: bool
    content: str
    elapsed_ms: int
    # 「查了但没有结果」，区别于 `ok=False` 的「没跑成」。编排层据此决定
    # 这一对工具轨迹落不落库：没找到不落，故障照写（用户 2026-10-19 的规矩）。
    not_found: bool = False
    # 「有候选但证据不足」：ok=True 且 refused=True，编排层短路成固定拒答。
    refused: bool = False
    # ch08：实际重试次数、是否因超时失败、是否被权限/确认门拒绝。
    retries: int = 0
    timed_out: bool = False
    denied: bool = False


def ensure_tool_call_id(tool_call: dict) -> dict:
    """缺 id 的调用补一个，返回新 dict（不改调用方那份）。

    上游偶尔省略 tool call id。LangChain 对 `id` 缺失/为 None 的反应分别是
    `KeyError` 与返回裸 dict，都会让编排在取 `.content` 时炸掉。在进入
    编排/引擎时补一次，回灌的 `ToolMessage` 与落库的 id 因此天然一致。
    """
    if tool_call.get("id"):
        return tool_call
    return {**tool_call, "id": f"call_{uuid.uuid4().hex[:12]}"}


def _render_validation_error(exc: ValidationError) -> str:
    """把 pydantic 的报错压成一句模型能用的话（字段 + 原因）。"""
    problems = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or "参数"
        problems.append(f"{field}（{err['msg']}）")
    return "参数不合法：" + "、".join(problems)


async def run_tool(
    tool: BaseTool,
    tool_call: dict,
    *,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
) -> ToolOutcome:
    """兼容壳：转调 `engine.execute`，`allow_write=True`（调用方已确认）。"""
    from app.tools.catalog import catalog
    from app.tools.engine import execute
    from app.tools.spec import spec_from_tool

    spec = catalog.get(getattr(tool, "name", "") or "")
    if spec is None or spec.tool is not tool:
        spec = spec_from_tool(tool, source="builtin")
    return await execute(
        tool_call,
        conversation_id=current_conversation_id.get(),
        allow_write=True,
        artifacts=current_turn_artifacts.get(),
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        spec=spec,
    )
