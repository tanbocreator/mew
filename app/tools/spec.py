"""工具的统一规格（ch08 spec §5.1）。

不管内置还是 MCP，进清单必须三样齐：工具名、用途描述、JSON Schema 参数
定义。三样缺一不可——少了描述模型不知道什么时候调，少了 schema 执行引擎
没法前置校验，少了名字执行时找不到。注册时就把缺的拦住，不等到线上。

`ToolSpec` 里带 `BaseTool` 方便执行，但**它不能进检查点**（`AsyncSqliteSaver`
序列化不了 Python 对象）。要进 State 的只存 `spec_snapshot()` 的纯 dict。
"""

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import BaseTool

ToolPermission = Literal["read", "write"]


@dataclass(frozen=True)
class ToolSpec:
    """一条工具登记项。`source` 是 `builtin` / `mcp:<server>` / `unknown`。"""

    tool: BaseTool
    name: str
    description: str
    parameters: dict[str, Any]
    source: str
    permission: ToolPermission = "read"
    server_name: str | None = None
    timeout_seconds: float | None = None
    max_retries: int | None = None


def _parameters_of(tool: BaseTool) -> dict[str, Any]:
    """从 LangChain 工具取 JSON Schema 参数定义。

    `@tool` 生成的是 pydantic 类；MCP 适配器也可能直接给 dict。两种情况
    都收。**拿不到就报错**：三要素缺一不可（spec §5.1），静默给空 schema
    等于把执行前校验关掉，畸形插件/MCP 工具不该进清单。
    """
    schema = getattr(tool, "args_schema", None)
    if isinstance(schema, dict):
        return schema
    model_json_schema = getattr(schema, "model_json_schema", None)
    if callable(model_json_schema):
        return model_json_schema()
    name = getattr(tool, "name", "") or "?"
    raise ValueError(f"工具 {name} 缺少可用的 JSON Schema 参数定义")


def spec_from_tool(
    tool: BaseTool,
    *,
    source: str,
    permission: ToolPermission = "read",
    server_name: str | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
) -> ToolSpec:
    """把一个 `BaseTool` 变成统一登记项；缺名/缺描述直接报错。"""
    name = (getattr(tool, "name", "") or "").strip()
    if not name:
        raise ValueError(f"工具缺少名字：{tool!r}")
    description = (getattr(tool, "description", "") or "").strip()
    if not description:
        raise ValueError(f"工具 {name} 缺少用途描述")
    return ToolSpec(
        tool=tool,
        name=name,
        description=description,
        parameters=_parameters_of(tool),
        source=source,
        permission=permission,
        server_name=server_name,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )


def spec_snapshot(spec: ToolSpec) -> dict[str, Any]:
    """纯数据快照：可 JSON 序列化、可进检查点；不含 `BaseTool`。"""
    return {
        "name": spec.name,
        "description": spec.description,
        "parameters": spec.parameters,
        "source": spec.source,
        "permission": spec.permission,
        "server_name": spec.server_name,
        "timeout_seconds": spec.timeout_seconds,
        "max_retries": spec.max_retries,
    }
