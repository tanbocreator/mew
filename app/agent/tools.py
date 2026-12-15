"""Agent 可见的工具：catalog（内置 + MCP）+ 一个纯 UI 的元工具。

`suggest_actions` 不是业务工具：不查数据、不写库、不落工具轨迹、不落
审计。它只把「转人工 / 建工单」的建议变成前端的可选按钮，让用户自己点。
把它排除在 catalog 之外，是为了不改变工具注册表的历史语义。

ch08 起业务工具清单不再手写：`agent_tools_for(snapshot)` 按本轮快照
（纯 dict 名字）回 catalog 解析 `BaseTool`，末尾追加元工具。快照为 None
时用当前 catalog（旧测试/脚本兼容）。
"""

from collections.abc import Sequence
from typing import Literal

from langchain_core.tools import BaseTool, tool

from app.tools.catalog import catalog

ActionId = Literal["transfer_human", "create_ticket"]


@tool
async def suggest_actions(
    actions: list[ActionId],
    reason: str,
    ticket_type: Literal["售后", "投诉", "咨询"] = "售后",
) -> str:
    """把「转人工 / 建工单」的建议交给前端，由用户自己点。

    这不是查询工具：不查任何数据、不写库、不代表已执行。只在判断需要
    人工介入或建工单时调用；调用后继续用正常文字回答。

    Args:
        actions: 建议给用户的可选动作，只能是 transfer_human 或 create_ticket。
        reason: 一句话说明为什么建议这两个动作。
        ticket_type: 若建议建工单，前端建单时使用的类型。
    """
    return "已记录建议，前端会显示对应按钮；不要在正文里再输出内部标记。"


def agent_tools_for(snapshot: Sequence[dict] | None = None) -> list[BaseTool]:
    """按本轮工具快照解析 Agent 可见工具，末尾追加 `suggest_actions`。

    快照只存纯 dict（不能带 `BaseTool`，否则检查点序列化不了）；这里按
    名字回 catalog 取真对象。名字在快照里但目录里已消失（极端并发）就
    跳过，执行时会按「未知工具」失败回灌。
    """
    if snapshot is None:
        tools = catalog.agent_tools()
    else:
        tools = []
        for item in snapshot:
            name = item.get("name") if isinstance(item, dict) else None
            spec = catalog.get(name) if name else None
            if spec is not None:
                tools.append(spec.tool)
    return [*tools, suggest_actions]


AGENT_TOOLS = agent_tools_for()
AGENT_TOOLS_BY_NAME = {t.name: t for t in AGENT_TOOLS}
