"""Agent 可见的工具：ch02 的五个 + 一个纯 UI 的元工具。

`suggest_actions` 不是业务工具：不查数据、不写库、不落工具轨迹。它只把
「转人工 / 建工单」的建议变成前端的可选按钮，让用户自己点。把它排除在
`app.tools.ALL_TOOLS` 之外，是为了不改变 ch02 工具注册表的历史语义。
"""

from typing import Literal

from langchain_core.tools import tool

from app.tools import ALL_TOOLS, TOOLS_BY_NAME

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


AGENT_TOOLS = [*ALL_TOOLS, suggest_actions]
AGENT_TOOLS_BY_NAME = {**TOOLS_BY_NAME, "suggest_actions": suggest_actions}
