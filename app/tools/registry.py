"""内置工具注册表 + 插件目录自动发现（ch08 spec §5.2）。

工具清单只有一个来源。新加一个内置工具 = 在 `app/tools/plugins/` 放一个
.py 文件，模块里调用 `register_tool(...)`；启动时整目录 import。不改
`registry.py`、不改 `app/agent/*`——这是验收 1 的「只做注册动作」。

重名直接抛错：内置重名是代码 bug，不能静默让后一个覆盖前一个——症状会
变成「模型偶尔不调某个工具」，看起来像运气问题。
"""

import importlib.util
import sys
import uuid
from pathlib import Path

from langchain_core.tools import BaseTool

from app.tools.spec import (
    ToolPermission,
    ToolSpec,
    spec_from_tool,
)

PLUGINS_DIR = Path(__file__).resolve().parent / "plugins"

_REGISTRY: dict[str, ToolSpec] = {}


class ToolRegistryError(Exception):
    """内置工具重名 / 插件登记冲突。启动期错误，不吞。"""


def register_tool(
    tool: BaseTool,
    *,
    permission: ToolPermission = "read",
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
) -> ToolSpec:
    """登记一个内置工具；返回登记项。重名抛 `ToolRegistryError`。"""
    spec = spec_from_tool(
        tool,
        source="builtin",
        permission=permission,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )
    if spec.name in _REGISTRY:
        raise ToolRegistryError(f"内置工具重名：{spec.name}")
    _REGISTRY[spec.name] = spec
    return spec


def registry_specs() -> tuple[ToolSpec, ...]:
    """按登记顺序返回全部内置工具（顺序即模型看到的顺序）。"""
    return tuple(_REGISTRY.values())


def reset_registry_for_tests() -> None:
    """清空注册表；单测用来隔离插件/内置登记。"""
    _REGISTRY.clear()


def load_plugins(directory: Path | None = None) -> int:
    """扫描目录里的 `*.py` 并逐个 import；返回执行的文件数。

    跳过 `_` 开头的文件（含 `__init__.py`）。模块在 import 时调用
    `register_tool(...)` 完成登记。用 `spec_from_file_location` 而不是
    `pkgutil` + `sys.path` 改动：测试可以指向 tmp_path，不污染导入路径。
    """
    path = Path(directory) if directory is not None else PLUGINS_DIR
    if not path.is_dir():
        return 0
    loaded = 0
    for file in sorted(path.glob("*.py")):
        if file.name.startswith("_"):
            continue
        module_name = f"mew_tool_plugin_{file.stem}_{uuid.uuid4().hex[:8]}"
        spec = importlib.util.spec_from_file_location(module_name, file)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        loaded += 1
    return loaded
