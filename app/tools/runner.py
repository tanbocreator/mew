"""工具执行的外壳：超时、重试、错误回灌（spec §6.2-6.4）。

编排层只管"调哪个工具、拿回来的话怎么回灌"，超时重试和失败文案都在这里。
放在一处的理由是**失败必须变成话**：工具挂了要回灌一条人话给模型，
让它组织一个诚实的回答，而不是留个空结果让模型拿常识去补（spec §6.4）。
"""

import asyncio
import json
import time
import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool
from pydantic import ValidationError

from app.config import settings

# 当前会话 id。`create_ticket` 要拿它建工单、把会话置「已转人工」（spec §6.5），
# 但它**不能进工具签名**——进了就会出现在 JSON Schema 里，模型会开始给它编值。
# contextvar 而不是模块级全局：同一进程里并发处理多个会话，全局变量会被
# 后一个请求覆盖掉前一个，而那正是"工单挂到了别人会话上"。
current_conversation_id: ContextVar[int | None] = ContextVar(
    "current_conversation_id", default=None
)


def set_current_conversation(conversation_id: int) -> Token:
    """设置当前会话，返回的 token 用来在 finally 里还原。

    返回 token 而不是提供 reset 函数：调用方必须在 finally 里 reset，
    否则同一个 task 复用时会话 id 会串到下一轮（spec §6.5）。
    """
    return current_conversation_id.set(conversation_id)


@dataclass
class TurnArtifacts:
    """一轮对话里工具留下的、不属于文本结果的副产物。

    引用快照必须在工具返回前就抓稳：回答开始后再去查库，断连或写队列
    丢弃时就会丢引用。ContextVar 让它不进工具签名，也不污染 `rag/`。
    """

    citations: list = field(default_factory=list)


current_turn_artifacts: ContextVar[TurnArtifacts | None] = ContextVar(
    "current_turn_artifacts", default=None
)


class ToolNotFound(Exception):
    """工具**查了、但没有结果**（比如 `query_faq` 一条都没命中）。

    由工具自己抛，`run_tool` 把它翻成 `not_found=True` 的正常结果——
    **不是失败**：回灌给模型的语气是"库里确实没有"，不是"工具出故障了"。
    两条理由让它是异常而不是返回值：

    - 工具的正常返回类型是"数据"（str / dict），"没有数据"硬塞进返回值里
      要靠约定识别，而约定是最容易在新增工具时忘掉的东西；
    - 抛出来之后 `run_tool` 能**只在一处**决定它不重试、不按故障渲染。

    注意它必须被 `run_tool` 在 `except Exception` **之前**接住，否则会被
    当成可重试的故障——同一个确定的结果重试几次都是没有结果。
    """


class ToolRefusal(Exception):
    """工具查到了候选，但证据不足，明确拒答（spec §11.1）。

    与 `ToolNotFound` 的区别：不是「没有」，而是「有但不够可靠」。
    与普通故障的区别：这是**确定的结果**，不重试、不渲染成故障，
    `run_tool` 把它翻成 `ok=True, refused=True`，编排层据此短路成
    固定拒答话术，不再给模型第二轮胡说八道的机会。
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


def ensure_tool_call_id(tool_call: dict) -> dict:
    """缺 id 的调用补一个，返回新 dict（不改调用方那份）。

    上游偶尔省略 tool call id（OpenAI 兼容端一般不会，但不违法）。LangChain
    的实际行为实测是：`id` 缺失 → 工具内部 `KeyError: 'id'`；`id=None` →
    **返回裸 dict** 而不是 `ToolMessage`。两条都会让编排在取 `.content` 时
    炸掉，用户看到 `tool_start` 后跟一个内部错误。

    在进入编排时补一次，回灌的 `ToolMessage`、落库的 `tool_calls[0].id` 与
    模型看到的 id 因此天然一致。
    """
    if tool_call.get("id"):
        return tool_call
    return {**tool_call, "id": f"call_{uuid.uuid4().hex[:12]}"}


def _as_text(content: Any) -> str:
    """把工具返回的内容拍成字符串。

    `@tool` 对 dict 返回值已经做了 JSON 编码（中文不转义），直接用它；
    这条分支是给返回 list 之类没被自动编码的情况兜底。
    """
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def _render_validation_error(exc: ValidationError) -> str:
    """把 pydantic 的报错压成一句模型能用的话。

    只保留"哪个字段、为什么"，不搬 pydantic 那句英文原文和它那行文档链接
    ——这段话是要回灌给模型的，链接对它没有意义，字段名才是它要改的东西。
    """
    problems = []
    for err in exc.errors():
        # loc 是 ('order_id',) 或 ('item', 0, 'name') 这样的元组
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
    """执行一次工具调用，失败也返回 `ToolOutcome`（`ok=False`）。

    **不抛异常的例外只有一个：`asyncio.CancelledError`。** 它继承自
    `BaseException`，所以下面的 `except Exception` 天然漏得过去——但这条
    不是巧合，是选 `Exception` 而不是 `BaseException` 的理由。客户端断连时
    `wait_for` 会把取消传播进来，必须继续往上抛：把它吞成一条"工具失败"
    回灌给模型，用户重连后就会看到一句从没发生过的"查询失败"。

    另有两类**不是失败**的结果：工具抛 `ToolNotFound`（查了但没有）与
    `ToolRefusal`（有候选但证据不足）。它们既不重试、也不渲染成故障，
    只把 `not_found` / `refused` 标出来——编排层据此决定轨迹落不落库、
    要不要短路成固定拒答（见两个异常的 docstring）。

    `timeout_seconds` / `max_retries` 默认读 settings；`query_faq` 用它们
    覆盖成更长的 RAG 超时与零重试（改写+嵌入+检索+重排+自评，重试没有意义）。

    两类失败的处理刻意不同（spec §6.2 / §6.3）：
    - **参数校验失败不重试**：同样的参数重试一百次还是同样的结果，
      重试只是把确定的失败拖成慢的失败。直接回灌，让模型改参数重问。
    - **超时与执行期异常重试**到 `tool_max_retries`：这些是"抖一下就好"的
      那一类，将来接上真实系统 API 才有意义（mock 不会抖）。

    `tool_call` 必须是**完整的 LangChain ToolCall**——`name` / `args` / `id`
    之外还要有 `"type": "tool_call"`。缺了 `type` 它会被当成**裸参数 dict**
    解析，报错是「order_id（Field required）」这种指向错误方向的话，回灌给
    模型它就开始瞎改参数。编排从 `accumulated.tool_calls` 拿到的天然带这个
    字段，手搓调用（如将来的 Agent 循环）要自己补上。

    `id` 缺失或为空时这里会补一个（见 `ensure_tool_call_id`）：LangChain 对
    这两种情况的反应分别是抛 `KeyError` 和返回裸 dict，都不是我们想要的。
    """
    tool_call = ensure_tool_call_id(tool_call)
    tool_call_id = tool_call["id"]
    started = time.perf_counter()
    timeout = (
        settings.tool_timeout_seconds
        if timeout_seconds is None
        else timeout_seconds
    )
    retries = settings.tool_max_retries if max_retries is None else max_retries
    attempts = 1 + max(0, retries)
    last_exc: Exception | None = None

    for _ in range(attempts):
        try:
            message = await asyncio.wait_for(
                tool.ainvoke(tool_call), timeout=timeout
            )
        except ToolNotFound as exc:
            # 必须在 `except Exception` 之前。查不到是**确定的结果**，不是
            # 抖一下——重试只会把"没有"再问一遍，而且重试计数会把它记成故障。
            return ToolOutcome(
                tool_call_id=tool_call_id,
                name=tool.name,
                ok=True,  # 工具跑成了，只是没查到（阶段 7 就定下的口径）
                content=str(exc),
                elapsed_ms=_elapsed_ms(started),
                not_found=True,
            )
        except ToolRefusal as exc:
            # 同样必须在 `except Exception` 之前：证据不足是确定结果，
            # 重试不会让证据变多，只会把拒答拖成超时。
            return ToolOutcome(
                tool_call_id=tool_call_id,
                name=tool.name,
                ok=True,
                content=str(exc),
                elapsed_ms=_elapsed_ms(started),
                refused=True,
            )
        except ValidationError as exc:
            return ToolOutcome(
                tool_call_id=tool_call_id,
                name=tool.name,
                ok=False,
                # 补一句"请重新调用"：回灌的内容越明确，模型越不容易
                # 拿常识凑答案——它会照着重来，而不是转头编一个订单状态。
                content=f"{_render_validation_error(exc)}。请修正参数后重新调用这个工具。",
                elapsed_ms=_elapsed_ms(started),
            )
        except Exception as exc:
            last_exc = exc
        else:
            return ToolOutcome(
                tool_call_id=tool_call_id,
                name=tool.name,
                ok=True,
                content=_as_text(message.content),
                elapsed_ms=_elapsed_ms(started),
            )

    assert last_exc is not None  # attempts >= 1，循环至少跑过一次
    return ToolOutcome(
        tool_call_id=tool_call_id,
        name=tool.name,
        ok=False,
        content=_render_failure(tool.name, last_exc, attempts, timeout),
        elapsed_ms=_elapsed_ms(started),
    )


def _elapsed_ms(started: float) -> int:
    """整段耗时，含重试。

    含重试才是用户实际等掉的时间；只算最后一次会让 SSE 状态帧上的数字
    和用户看到的延迟对不上。
    """
    return int((time.perf_counter() - started) * 1000)


def _render_failure(
    tool_name: str, exc: Exception, attempts: int, timeout: float
) -> str:
    """失败文案也是给模型读的（spec §6.4）。

    三类信息缺一不可：**哪个工具**失败了、**为什么**（超时还是报错）、
    以及"别猜"。少了最后一句，模型很容易把失败当成"查到了空结果"，
    然后用自己的常识把订单状态补上——那是 ch01 花了整章按住的幻觉。
    """
    if isinstance(exc, TimeoutError):
        reason = f"查询超时（超过 {timeout:g} 秒）"
    else:
        reason = f"执行出错（{type(exc).__name__}）"
    retried = f"，已重试 {attempts - 1} 次" if attempts > 1 else ""
    return (
        f"工具 {tool_name} {reason}{retried}。"
        f"这项信息这次没有查到，请如实告诉用户暂时查不到，不要凭常识推测。"
    )
