"""工具层入口：登记内置工具、发现插件、暴露兼容清单（ch08 spec §5.2）。

**工具清单本身就是 Prompt 的一部分**：加一个工具等于给模型多一个选择，
所以加工具要连同评估集一起改，不能只改代码。

ch08 起清单不再手写：`register_builtins()` 登记内置工具（当前四个），
`load_plugins()` 扫 `app/tools/plugins/`，`catalog` 合并内置与 MCP。
`ALL_TOOLS` / `TOOLS_BY_NAME` 保留给旧调用点（脚本、既有测试）；Agent
运行时用的是 per-turn 的 `catalog.snapshot()`。
"""

from app.tools.builtins import register_builtins
from app.tools.registry import load_plugins

register_builtins()
load_plugins()

# import 放在登记之后：catalog 在构造时对内置清单做快照，先登记再建目录。
from app.tools.catalog import catalog  # noqa: E402

ALL_TOOLS = catalog.agent_tools()
TOOLS_BY_NAME = {spec.name: spec.tool for spec in catalog.specs()}

__all__ = ["ALL_TOOLS", "TOOLS_BY_NAME"]
