"""RAG 知识库：离线切块/构建/挖掘与在线语义检索。

本包只 import 更下层（config / repositories / models / llm），
不反向依赖 routers。子模块按需 import，避免 `__init__` 里循环导入。
"""
