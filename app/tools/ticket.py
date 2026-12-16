"""`create_ticket`：建工单并把会话转人工（spec §5.3 / §6.5）。

两个动作在业务上是一个整体：只建单不转人工的话，那张工单在后台队列里
筛不出来（筛选条件是「已转人工」），用户以为有人会联系他，实际没人看得到。

**但它们不是原子的一对。** 仓储层的规矩是"一个函数一个完整短事务"
（`repositories/conversations.py` 的模块 docstring 有论证），`insert_ticket`
和 `set_status` 各自 commit——把两者并成一个事务要改 Task 3 已经测过的
仓储接口，收益配不上代价。这里能做的只有**定序**：先建单、后转人工。
反过来的话，中途失败会留下一张"已转人工但没有工单"的会话，客服看到的是
一个转接过来却无单可办的空会话；而先建单的话，失败至少留下一张能查到的单。

残余风险，记在 `dev-notes/ch02.md` 与 `dev-notes/ch08.md`：

1. 两次 commit 之间断连 → 工单在、会话没转人工。
2. ch08 起写工具默认 0 自动重试（`actions.py` 也显式 `max_retries=0`），
   重试重复建单不再是本工具的路径；但用户确认后进程若崩在「已写 tickets、
   未落检查点」窗口，重试 resume 仍可能重复建单（ch08 spec §17）。
"""

from typing import Literal

from langchain_core.tools import tool

from app.db import async_session_factory
from app.repositories.conversations import set_status
from app.repositories.tickets import insert_ticket
from app.tools.runner import current_conversation_id

# 三个值必须与 `tickets.ticket_type` 的 ENUM 一字不差（spec §5.3）。
# **不复用 ch01 的 `IssueType`**：那个有九个值（退款/换货/维修/物流/发票/…），
# 传「物流」进来是数据库层的 DataError——而且只在真库上炸，单测看不见。
# 这个 Literal 会变成 JSON Schema 里的 enum，所以它同时也是 Prompt。
TicketType = Literal["售后", "投诉", "咨询"]


@tool
async def create_ticket(description: str, ticket_type: TicketType) -> str:
    """为用户创建一张人工客服工单，并把当前会话转给人工。

    只在用户明确要求建工单时使用；问题描述缺失时先追问用户，不要编造。
    系统会先把工单预览交给用户确认，确认后才真正创建。

    Args:
        description: 用户问题的简要描述，必须来自用户原话或其概括（保留用户提到的订单号、时间、现象）；用户没提订单号就不要编造或追问。
        ticket_type: 工单类型，只能是这三个值之一。
    """
    conversation_id = current_conversation_id.get()
    if conversation_id is None:
        # 装配错误：路由忘了 `set_current_conversation`（spec §6.5）。
        # 主动拦住而不是拿 None 去插库——MySQL 上那条外键/非空报错会指向
        # SQL，而真正的原因在路由那一行，隔着一整条调用链。
        raise RuntimeError(
            "create_ticket 被调用时没有当前会话上下文，"
            "路由层漏了 set_current_conversation"
        )

    async with async_session_factory() as session:
        # 顺序不能反：两次 commit 中间失败时，"有单没转人工"还能查回来，
        # "转了人工没单"客服就只剩一个空会话（见模块 docstring）。
        ticket_no = await insert_ticket(
            session,
            conversation_id=conversation_id,
            description=description,
            ticket_type=ticket_type,
        )
        await set_status(session, conversation_id, "已转人工")

    return f"工单已创建：编号 {ticket_no}，类型「{ticket_type}」，状态「待处理」。"
