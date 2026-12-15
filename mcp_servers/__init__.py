"""两个业务 MCP Server（独立进程，Streamable HTTP）。

`logistics` 与 `after_sales` 只依赖 `mock_data` 与 MCP SDK，**不 import
`app`**——Server 是独立进程，不能把数据库 / RAG / 重排一起拖进来。
"""
