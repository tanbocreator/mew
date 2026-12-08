"""指代消解 + Query 改写（ch06 正式版）。

一次结构化调用做三件事：

1. 用最近几轮**纯文本**历史把当前问题补全（「它能退吗」→「订单 1001 能退吗」）；
2. 把口语归一成标准问法，顺带产出检索关键词；
3. 判断问题是否必须结合某一张具体订单（`needs_order`），以及历史/原话里
   逐字出现的订单号（`order_id`）。

三条硬边界：

- **不编订单号**：`order_id` 必须是「当前原话 + 历史转写」的子串，否则丢弃；
- **不强行改写**：模型返回空 resolved_query 时退回原话；
- **fail-open**：上游超时/报错/解析失败都退回原话；槽位续跑时至少要保住
  已选订单号，否则用户点了卡片却丢单。

`selected_order_id` 是槽位续跑的隐藏回填值：它比模型判断更权威，调用方
强制把它写进结果。
"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from pydantic import BaseModel, Field

from app.config import settings
from app.llm import get_chat_model
from app.prompts.coreference import COREFERENCE_SYSTEM_PROMPT
from app.rag.query_understanding import clean_keywords

logger = logging.getLogger(__name__)

MAX_KEYWORDS = 8


@dataclass(frozen=True)
class QueryUnderstanding:
    """一次指代消解的结果。`order_id` 非空时 `needs_order` 必为 True。"""

    resolved_query: str
    keywords: list[str]
    order_id: str | None
    needs_order: bool


class QueryUnderstandingDraft(BaseModel):
    """送给 `with_structured_output` 的 schema；字段描述会进入 JSON schema。"""

    resolved_query: str = Field(
        description="补全后的完整问题；问题已完整时原样返回用户原话"
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="检索用关键词与同义词，最多 8 个；不要整句，不要编造实体",
    )
    order_id: str | None = Field(
        default=None,
        description=(
            "用户原话或对话历史里逐字出现的订单号；没有就 null，"
            "绝对不要编造或推测"
        ),
    )
    needs_order: bool = Field(
        default=False,
        description="是否必须结合某一张具体订单才能回答；泛政策问题给 false",
    )


def _render_history(history: Sequence[BaseMessage], limit: int) -> str:
    """只保留最近 N 条纯文本 Human/AI；跳过工具消息与带 tool_calls 的 AI。

    ToolMessage 里可能有内部数据，带 tool_calls 的 AIMessage 没有可读正文；
    把它们塞进指代 Prompt 只会制造噪音。
    """
    entries: list[str] = []
    for message in history:
        if isinstance(message, HumanMessage):
            text = message.text.strip()
            if text:
                entries.append(f"用户：{text}")
            continue
        if isinstance(message, AIMessage):
            if getattr(message, "tool_calls", None):
                continue
            text = message.text.strip()
            if text:
                entries.append(f"客服：{text}")
    return "\n".join(entries[-limit:])


def _fallback(
    question: str, selected_order_id: str | None
) -> QueryUnderstanding:
    """失败兜底。有已选订单时必须保住它，否则用户点了卡片却丢单。"""
    hint = (selected_order_id or "").strip()
    if hint:
        return QueryUnderstanding(
            f"{question}（订单 {hint}）", [], hint, True
        )
    return QueryUnderstanding(question, [], None, False)


async def resolve_query(
    question: str,
    history: Sequence[BaseMessage] | None = None,
    *,
    history_text: str | None = None,
    summary: str | None = None,
    model=None,
    timeout: float | None = None,
    selected_order_id: str | None = None,
) -> QueryUnderstanding:
    """把当前问题补全成 `QueryUnderstanding`；任何失败都退回原话。

    ch07 起允许直接传 `history_text`（路由用 MySQL 历史渲染好的滑窗）和
    `summary`（`conversations.summary` 投影）；旧 `history` 参数保留，
    给单测/兼容调用方用。
    """
    question = question.strip()
    if not question:
        hint = (selected_order_id or "").strip() or None
        return QueryUnderstanding("", [], hint, bool(hint))

    if history_text is None:
        history_text = _render_history(
            history or [], settings.coreference_history_messages
        )
    summary_text = (summary or "").strip()

    parts: list[str] = []
    if summary_text:
        parts.append("早期对话梗概：\n" + summary_text)
    if history_text:
        parts.append("对话历史：\n" + history_text)
    parts.append("当前问题：" + question)
    hint = (selected_order_id or "").strip()
    if hint:
        parts.append("[已选订单] " + hint)
    human = "\n\n".join(parts)

    model = model or get_chat_model()
    wait = (
        timeout
        if timeout is not None
        else settings.coreference_timeout_seconds
    )

    try:
        structured = model.with_structured_output(
            QueryUnderstandingDraft, method="function_calling"
        )
        draft = await asyncio.wait_for(
            structured.ainvoke(
                [
                    SystemMessage(content=COREFERENCE_SYSTEM_PROMPT),
                    HumanMessage(content=human),
                ]
            ),
            timeout=wait,
        )
    except Exception as exc:  # noqa: BLE001 - 指代失败必须 fail-open
        logger.warning("指代消解失败，退回原话：%s", exc)
        return _fallback(question, selected_order_id)

    haystack = question + "\n" + history_text + "\n" + summary_text
    order_id = (draft.order_id or "").strip() or None
    if order_id and order_id not in haystack:
        logger.warning(
            "指代结果里的订单号 %r 不在用户原话或历史里，已丢弃", order_id
        )
        order_id = None

    resolved_query = (draft.resolved_query or "").strip() or question

    if hint:
        # 槽位回填的订单号比模型判断更权威：强制覆盖并补进问题。
        order_id = hint
        needs_order = True
        if hint not in resolved_query:
            resolved_query = f"{resolved_query}（订单 {hint}）"
    else:
        needs_order = bool(draft.needs_order or order_id is not None)

    return QueryUnderstanding(
        resolved_query=resolved_query,
        keywords=clean_keywords(draft.keywords, max_items=MAX_KEYWORDS),
        order_id=order_id,
        needs_order=needs_order,
    )
