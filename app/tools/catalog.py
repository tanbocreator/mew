"""工具目录：内置 + MCP 的合并视图（ch08 spec §5.3）。

Agent 绑定、执行查找、审计来源、静态预算估算全部从这里取，没有第二份
手写清单。内置在 import 时登记完；MCP 在每轮依赖阶段 `refresh()` 现问
现拿，失败保留 last-known-good。

`snapshot()` 只返回纯 dict：它会进检查点，不能带 `BaseTool`。
"""

import asyncio
import time

from langchain_core.tools import BaseTool

from app.tools.registry import registry_specs
from app.tools.spec import ToolSpec, spec_snapshot

# 以后若要把某个 MCP 工具定为写权限，必须在这里显式登记；
# Server 自己的 annotations/description 永远不参与权限判定（spec §5.3）。
MCP_WRITE_TOOLS: frozenset[tuple[str, str]] = frozenset()

_REFRESH_COALESCE_SECONDS = 0.5


class ToolCatalog:
    """进程级工具目录。内置快照 + MCP 缓存。"""

    def __init__(self) -> None:
        self._builtin_specs: tuple[ToolSpec, ...] = registry_specs()
        self._mcp_specs: dict[str, list[ToolSpec]] = {}
        self._last_refresh = 0.0
        self._lock = asyncio.Lock()

    async def refresh(self) -> None:
        """发现 MCP 工具。本任务还没有 MCP 客户端，先留 no-op。"""
        return None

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


catalog = ToolCatalog()
