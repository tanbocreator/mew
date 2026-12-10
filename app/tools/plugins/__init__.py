"""内置工具插件目录。

新工具放一个 `*.py` 文件进来，模块里调用
`app.tools.registry.register_tool(...)` 即可；`app/tools/__init__.py` 在
import 时调用 `load_plugins()` 自动发现。`_` 开头的文件会被跳过。
"""
