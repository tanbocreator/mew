"""工具目录：内置 + MCP 的合并视图（ch08 spec §5.3）。

Agent 绑定、执行查找、审计来源、静态预算估算全部从这里取，没有第二份
手写清单。内置在 import 时登记完；MCP 在每轮依赖阶段 `refresh()` 现问
现拿，失败保留 last-known-good。

`snapshot()` 只返回纯 dict：它会进检查点，不能带 `BaseTool`。
"""

import asyncio
import logging
import time

from langchain_core.tools import BaseTool

from app.config import settings
from app.tools import mcp_client
from app.tools.registry import registry_specs
from app.tools.spec import ToolSpec, spec_from_tool, spec_snapshot

logger = logging.getLogger(__name__)

# 以后若要把某个 MCP 工具定为写权限，必须在这里显式登记；
# Server 自己的 annotations/description 永远不参与权限判定（spec §5.3）。
MCP_WRITE_TOOLS: frozenset[tuple[str, str]] = frozenset()

# 0.5s 内的重复 refresh 复用上一轮结果：合并突发请求，同时保证手工验收
# 「改完 Server 立刻问」能在下一次请求拿到新清单。
_REFRESH_COALESCE_SECONDS = 0.5


class ToolCatalog:
    """进程级工具目录。内置快照 + MCP 缓存。"""

    def __init__(self) -> None:
        self._builtin_specs: tuple[ToolSpec, ...] = registry_specs()
        self._mcp_specs: dict[str, list[ToolSpec]] = {}
        self._last_refresh = 0.0
        # pytest-asyncio 每个用例一个新事件循环；锁不能跨循环复用。
        self._locks: dict[int, asyncio.Lock] = {}

    def _lock_for_loop(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        key = id(loop)
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    async def refresh(self) -> None:
        """按 Server 并行发现 MCP 工具；失败保留旧缓存并 warning。"""
        async with self._lock_for_loop():
            now = time.monotonic()
            if (
                self._last_refresh
                and now - self._last_refresh < _REFRESH_COALESCE_SECONDS
            ):
                return
            self._last_refresh = now

            client = mcp_client.get_mcp_client()
            server_names = list(mcp_client.server_connections())
            results = await asyncio.gather(
                *[
                    asyncio.wait_for(
                        client.get_tools(server_name=name),
                        timeout=settings.mcp_discovery_timeout_seconds,
                    )
                    for name in server_names
                ],
                return_exceptions=True,
            )

            for server_name, result in zip(server_names, results):
                if isinstance(result, Exception):
                    logger.warning(
                        "mcp_refresh_failed server=%s error=%s",
                        server_name,
                        result,
                    )
                    continue
                specs: list[ToolSpec] = []
                for tool in result:
                    permission = (
                        "write"
                        if (server_name, tool.name) in MCP_WRITE_TOOLS
                        else "read"
                    )
                    specs.append(
                        spec_from_tool(
                            tool,
                            source=f"mcp:{server_name}",
                            permission=permission,
                            server_name=server_name,
                        )
                    )
                self._mcp_specs[server_name] = specs
                logger.info(
                    "mcp_refresh server=%s tools=%d",
                    server_name,
                    len(specs),
                )
            self._log_duplicates()

    def _log_duplicates(self) -> None:
        seen = {spec.name for spec in self._builtin_specs}
        for specs in self._mcp_specs.values():
            for spec in specs:
                if spec.name in seen:
                    logger.error(
                        "mcp_tool_duplicate name=%s source=%s",
                        spec.name,
                        spec.source,
                    )
                seen.add(spec.name)

    def specs(self) -> list[ToolSpec]:
        """合并视图：内置在前，MCP 在后；重名跳过（内置优先）。"""
        merged: list[ToolSpec] = list(self._builtin_specs)
        seen = {spec.name for spec in merged}
        for server_name in self._mcp_specs:
            for spec in self._mcp_specs[server_name]:
                if spec.name in seen:
                    continue
                seen.add(spec.name)
                merged.append(spec)
        return merged

    def get(self, name: str) -> ToolSpec | None:
        for spec in self.specs():
            if spec.name == name:
                return spec
        return None

    def agent_tools(self) -> list[BaseTool]:
        return [spec.tool for spec in self.specs()]

    def snapshot(self) -> list[dict]:
        return [spec_snapshot(spec) for spec in self.specs()]

    def reset_for_tests(self) -> None:
        """重建内置快照、清 MCP 缓存；单测隔离用。"""
        self._builtin_specs = registry_specs()
        self._mcp_specs.clear()
        self._last_refresh = 0.0
        self._locks.clear()


catalog = ToolCatalog()
