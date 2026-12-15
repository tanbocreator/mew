"""统一工具执行引擎（ch08 spec §6）。

所有业务工具调用只走 `execute` 一处：查找 → JSON Schema 校验 → 权限门 →
超时/重试 → 结果格式化。审计在 ch08 Task 4 接入，本文件暂不写库。

失败分诊的口径（spec §6.2）：

- 参数不合法：前置校验拦下，不执行、不重试；
- 查询落空（`ToolNotFound`）/ 证据不足（`ToolRefusal`）：确定结果，
  `ok=True` + 标记，不重试、不渲染成故障；
- 真故障：超时 / 网络连接类算暂时性，读工具可重试；写工具 0 重试；
  其它异常不重试。所有失败都变成一句给模型读的人话（“别凭常识推测”）。
"""

import asyncio
import logging
import time

import httpx
import jsonschema
from pydantic import ValidationError

from app.config import settings
from app.tools import audit
from app.tools.catalog import catalog
from app.tools.format import as_text, format_result
from app.tools.runner import (
    ToolNotFound,
    ToolOutcome,
    ToolRefusal,
    TurnArtifacts,
    _render_validation_error,
    ensure_tool_call_id,
)
from app.tools.spec import ToolSpec

logger = logging.getLogger(__name__)


async def execute(
    tool_call: dict,
    *,
    conversation_id: int | None,
    allow_write: bool = False,
    artifacts: TurnArtifacts | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
    spec: ToolSpec | None = None,
) -> ToolOutcome:
    """执行一次工具调用，失败也返回 `ToolOutcome`（`ok=False`）。

    `spec` 显式传入时优先用它（兼容壳与单测）；否则回 catalog 按名字查。
    `conversation_id` 暂供审计使用（Task 4 接入），`artifacts` 由工具自己
    通过 contextvar 读取。
    """
    tool_call = ensure_tool_call_id(tool_call)
    tool_call_id = tool_call["id"]
    name = tool_call.get("name") or "未知工具"
    started = time.perf_counter()

    async def _done(
        outcome: ToolOutcome, *, source: str, status: str | None = None
    ) -> ToolOutcome:
        """审计后返回；审计自身 best-effort，不会改变 outcome。"""
        if outcome.name == "suggest_actions":
            # 纯 UI 元工具：不进注册中心、不落审计、不落工具轨迹（spec §5.3）。
            return outcome
        await audit.record_tool_audit(
            conversation_id=conversation_id,
            tool_call_id=outcome.tool_call_id,
            tool_name=outcome.name,
            source=source,
            arguments=tool_call.get("args") or {},
            result_summary=outcome.content if outcome.ok else None,
            status=status or _status_for(outcome),
            error=None if outcome.ok else outcome.content,
            retries=outcome.retries,
            elapsed_ms=outcome.elapsed_ms,
        )
        return outcome

    resolved = spec if spec is not None else catalog.get(name)
    if resolved is None:
        available = "、".join(item.name for item in catalog.specs())
        return await _done(
            ToolOutcome(
                tool_call_id=tool_call_id,
                name=name,
                ok=False,
                content=f"没有名为 {name} 的工具。可用的工具是：{available}。",
                elapsed_ms=_elapsed_ms(started),
            ),
            source="unknown",
        )

    args = tool_call.get("args") or {}
    try:
        errors = list(
            jsonschema.Draft202012Validator(
                resolved.parameters
            ).iter_errors(args)
        )
    except Exception as exc:  # noqa: BLE001 - 畸形 schema 不能打崩整轮
        logger.warning("工具参数定义不可用，%s：%s", resolved.name, exc)
        return await _done(
            ToolOutcome(
                tool_call_id=tool_call_id,
                name=resolved.name,
                ok=False,
                content=(
                    f"工具 {resolved.name} 的参数定义无法校验，这次没有执行。"
                    "请换用其它工具或如实告诉用户这项信息查不到。"
                ),
                elapsed_ms=_elapsed_ms(started),
            ),
            source=resolved.source,
        )
    if errors:
        return await _done(
            ToolOutcome(
                tool_call_id=tool_call_id,
                name=resolved.name,
                ok=False,
                content=_render_validation_errors(errors),
                elapsed_ms=_elapsed_ms(started),
            ),
            source=resolved.source,
            status=audit.STATUS_VALIDATION,
        )

    if resolved.permission == "write" and not allow_write:
        return await _done(
            ToolOutcome(
                tool_call_id=tool_call_id,
                name=resolved.name,
                ok=False,
                content=(
                    "该操作需要用户确认后才能执行，请先征求用户同意，"
                    "不要声称已经完成。"
                ),
                elapsed_ms=_elapsed_ms(started),
                denied=True,
            ),
            source=resolved.source,
            status=audit.STATUS_PERMISSION,
        )

    timeout = _timeout_for(resolved, timeout_seconds)
    retries = _retries_for(resolved, max_retries)
    attempts = 1 + max(0, retries)
    last_exc: Exception | None = None

    for attempt in range(attempts):
        try:
            message = await asyncio.wait_for(
                resolved.tool.ainvoke(tool_call), timeout=timeout
            )
        except ToolNotFound as exc:
            # 必须在 `except Exception` 之前：查不到是确定结果，不是故障。
            return await _done(
                ToolOutcome(
                    tool_call_id=tool_call_id,
                    name=resolved.name,
                    ok=True,
                    content=str(exc),
                    elapsed_ms=_elapsed_ms(started),
                    not_found=True,
                    retries=attempt,
                ),
                source=resolved.source,
            )
        except ToolRefusal as exc:
            return await _done(
                ToolOutcome(
                    tool_call_id=tool_call_id,
                    name=resolved.name,
                    ok=True,
                    content=str(exc),
                    elapsed_ms=_elapsed_ms(started),
                    refused=True,
                    retries=attempt,
                ),
                source=resolved.source,
            )
        except ValidationError as exc:
            return await _done(
                ToolOutcome(
                    tool_call_id=tool_call_id,
                    name=resolved.name,
                    ok=False,
                    content=(
                        f"{_render_validation_error(exc)}。"
                        "请修正参数后重新调用这个工具。"
                    ),
                    elapsed_ms=_elapsed_ms(started),
                    retries=attempt,
                ),
                source=resolved.source,
                status=audit.STATUS_VALIDATION,
            )
        except Exception as exc:  # noqa: BLE001 - 工具失败要变成话回灌
            last_exc = exc
            if not _is_transient(exc):
                logger.warning("工具执行失败，%s：%s", resolved.name, exc)
                return await _done(
                    _failure_outcome(
                        tool_call_id,
                        resolved.name,
                        exc,
                        started=started,
                        timeout=timeout,
                        retries=attempt,
                    ),
                    source=resolved.source,
                )
            logger.warning(
                "工具暂时性故障，%s：%s",
                resolved.name,
                exc,
            )
        else:
            try:
                formatted = format_result(resolved, message)
            except Exception as exc:  # noqa: BLE001 - 格式化失败退回原文
                logger.warning(
                    "工具结果格式化失败，退回原文，%s：%s",
                    resolved.name,
                    exc,
                )
                formatted = as_text(getattr(message, "content", message))
            return await _done(
                ToolOutcome(
                    tool_call_id=tool_call_id,
                    name=resolved.name,
                    ok=True,
                    content=formatted,
                    elapsed_ms=_elapsed_ms(started),
                    retries=attempt,
                ),
                source=resolved.source,
            )

    assert last_exc is not None  # attempts >= 1，循环至少跑过一次
    return await _done(
        _failure_outcome(
            tool_call_id,
            resolved.name,
            last_exc,
            started=started,
            timeout=timeout,
            retries=attempts - 1,
        ),
        source=resolved.source,
    )


def _status_for(outcome: ToolOutcome) -> str:
    """成功含 not_found/refused；失败再分超时与一般失败。"""
    if outcome.ok:
        return audit.STATUS_SUCCESS
    if outcome.timed_out:
        return audit.STATUS_TIMEOUT
    return audit.STATUS_FAILURE


def _timeout_for(spec: ToolSpec, explicit: float | None) -> float:
    if explicit is not None:
        return explicit
    if spec.timeout_seconds is not None:
        return spec.timeout_seconds
    if spec.source.startswith("mcp:"):
        return settings.mcp_tool_timeout_seconds
    return settings.tool_timeout_seconds


def _retries_for(spec: ToolSpec, explicit: int | None) -> int:
    if explicit is not None:
        return max(0, explicit)
    if spec.max_retries is not None:
        return max(0, spec.max_retries)
    if spec.permission == "write":
        return 0
    return max(0, settings.tool_max_retries)


def _leaf_exceptions(exc: BaseException) -> list[BaseException]:
    """把 ExceptionGroup 递归摊平成叶子异常。

    MCP 适配器用 anyio TaskGroup 建会话，连接失败会被包成
    `ExceptionGroup("unhandled errors in a TaskGroup", [ConnectError(...)])`；
    不摊平就看不出它是暂时性故障。
    """
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for sub in exc.exceptions:
            leaves.extend(_leaf_exceptions(sub))
        return leaves
    return [exc]


def _is_transient(exc: BaseException) -> bool:
    """只有网络抖动/超时算暂时性；业务错误重试只是把确定失败拖慢。"""
    for leaf in _leaf_exceptions(exc):
        if isinstance(
            leaf,
            (
                asyncio.TimeoutError,
                TimeoutError,
                ConnectionError,
                httpx.TransportError,
            ),
        ):
            return True
    return False


def _is_timeout(exc: BaseException) -> bool:
    return any(
        isinstance(leaf, (asyncio.TimeoutError, TimeoutError))
        for leaf in _leaf_exceptions(exc)
    )


def _exception_label(exc: BaseException) -> str:
    """失败文案用叶子异常类名，不把 ExceptionGroup 这种壳泄露给模型。"""
    leaves = _leaf_exceptions(exc)
    leaf = leaves[0] if leaves else exc
    return type(leaf).__name__


def _render_validation_errors(errors: list) -> str:
    """把 jsonschema 的报错压成一句模型能用的话（字段 + 原因）。"""
    problems: list[str] = []
    for err in errors:
        path = ".".join(str(part) for part in err.absolute_path)
        if err.validator == "required":
            problems.append(f"缺少必填参数（{err.message}）")
            continue
        reason = {
            "type": "类型不正确",
            "minimum": "小于最小值",
            "maximum": "超过最大值",
            "exclusiveMinimum": "小于最小值",
            "exclusiveMaximum": "超过最大值",
            "enum": "不在允许取值内",
        }.get(err.validator, err.message)
        problems.append(f"{path or '参数'}（{reason}）")
    return (
        "参数不合法：" + "、".join(problems) +
        "。请修正参数后重新调用这个工具。"
    )


def _failure_outcome(
    tool_call_id: str,
    name: str,
    exc: Exception,
    *,
    started: float,
    timeout: float,
    retries: int,
) -> ToolOutcome:
    if _is_timeout(exc):
        reason = f"查询超时（超过 {timeout:g} 秒）"
    else:
        reason = f"执行出错（{_exception_label(exc)}）"
    retried = f"，已重试 {retries} 次" if retries else ""
    return ToolOutcome(
        tool_call_id=tool_call_id,
        name=name,
        ok=False,
        content=(
            f"工具 {name} {reason}{retried}。"
            "这项信息这次没有查到，请如实告诉用户暂时查不到，"
            "不要凭常识推测。"
        ),
        elapsed_ms=_elapsed_ms(started),
        retries=retries,
        timed_out=_is_timeout(exc),
    )


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
