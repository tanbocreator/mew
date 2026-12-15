"""MCP 侧新 mock 的 re-export（实现归 `mock_data`）。

Server 只从 `mock_data` 取数；这个模块方便从 `mcp_servers` 侧 import，
不复制实现。
"""

from mock_data.return_flow import mock_return_progress
from mock_data.warranty import mock_warranty

__all__ = ["mock_return_progress", "mock_warranty"]
