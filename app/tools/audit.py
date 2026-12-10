"""工具审计写入（ch08 spec §8.3）。

**best-effort**：独立会话、2s 超时、任何异常只 warning。审计是旁路观测，
写不进去不能把成功的工具调用变成失败，也不能把权限拒绝变成工具故障。

单测通过 `tests/conftest.py` 的 autouse fixture 把 `record_tool_audit`
换成 no-op，不连真库；要断言审计内容的用例再 monkeypatch 成 recorder。
"""

import asyncio
import logging

from app.config import settings
from app.db import async_session_factory
from app.repositories.audit import insert_audit

logger = logging.getLogger(__name__)

STATUS_SUCCESS = "成功"
STATUS_FAILURE = "失败"
STATUS_TIMEOUT = "超时"
STATUS_VALIDATION = "校验拦下"
STATUS_PERMISSION = "权限拒绝"

_AUDIT_TIMEOUT_SECONDS = 2


def summary_text(text: str | None, limit: int | None = None) -> str | None:
    """把结果/错误压到 `limit` 字，超出加省略号。"""
    if text is None:
        return None
    limit = settings.tool_audit_summary_chars if limit is None else limit
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


async def record_tool_audit(
    *,
    conversation_id: int | None,
    tool_call_id: str | None,
    tool_name: str,
    source: str,
    arguments: dict | None,
    result_summary: str | None,
    status: str,
    error: str | None = None,
    retries: int = 0,
    elapsed_ms: int = 0,
) -> None:
    """写一条审计；失败只 warning，绝不向上抛。"""
    try:
        await asyncio.wait_for(
            _write(
                conversation_id=conversation_id,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                source=source,
                arguments=arguments,
                result_summary=result_summary,
                status=status,
                error=error,
                retries=retries,
                elapsed_ms=elapsed_ms,
            ),
            timeout=_AUDIT_TIMEOUT_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 - 审计不能反向拦工具
        logger.warning(
            "tool_audit_write_failed tool=%s status=%s error=%s",
            tool_name,
            status,
            exc,
        )


async def _write(**kwargs) -> None:
    async with async_session_factory() as session:
        await insert_audit(
            session,
            conversation_id=kwargs["conversation_id"],
            tool_call_id=kwargs["tool_call_id"],
            tool_name=kwargs["tool_name"],
            source=kwargs["source"],
            arguments=kwargs["arguments"],
            result_summary=summary_text(
                kwargs["result_summary"], settings.tool_audit_summary_chars
            ),
            status=kwargs["status"],
            error=kwargs["error"],
            retries=kwargs["retries"],
            elapsed_ms=kwargs["elapsed_ms"],
        )
