"""ch05 的 LangGraph 编排层。

依赖方向：`routers/` → `app/agent/` → `rag/`、`tools/`、`repositories/`。
`rag/` 与 `tools/` 不得反向 import 本包。
"""
