"""工具审计仓储（ch08 spec §8.1）。

与其它仓储同一规矩：一个函数一个完整短事务，写函数自带 commit。
审计是 best-effort，调用方（`app.tools.audit`）负责吞异常；本函数不吞，
写不进去要能感知到。
"""

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ToolAuditLog


async def insert_audit(
    session: AsyncSession,
    *,
    conversation_id: int | None,
    tool_call_id: str | None,
    tool_name: str,
    source: str,
    arguments: dict[str, Any] | None,
    result_summary: str | None,
    status: str,
    error: str | None,
    retries: int,
    elapsed_ms: int,
) -> None:
    """插一条审计并提交。"""
    session.add(
        ToolAuditLog(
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
        )
    )
    await session.commit()
