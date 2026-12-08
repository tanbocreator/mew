"""三层上下文的分组、划分、降级与截短（ch07 spec §7/§9）。

层的边界靠 MySQL `messages.id` 表达（`additional_kwargs["db_id"]`）：

    id <= summary_upto          已进摘要（模型只看 conversations.summary）
    summary_upto < id <= layer1_from   层 2，渲染成半压形态
    id > layer1_from            层 1，原文

所有函数都是纯函数：不读库、不调模型，输入是从 `messages` 行还原出来的
LangChain 消息。工具组（`A(tool_calls) → Tool* → A`）永远整组进出，
绝不拆到两层。
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)

from app.context.tokens import estimate_messages_tokens

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnGroup:
    """一个完整轮次：`H → A` 或 `H → A(tool_calls) → Tool* → A`。"""

    messages: list[BaseMessage]
    start_id: int
    end_id: int


@dataclass(frozen=True)
class LayerPlan:
    """一次分层规划的结果；路由/Agent 只读这份，不再自己切。"""

    layer1_messages: list[BaseMessage]
    layer2_messages: list[BaseMessage]  # 截短后，给模型看
    layer2_raw_messages: list[BaseMessage]  # 原文，给摘要任务看
    layer1_tokens: int
    layer2_tokens: int
    layer1_tokens_before: int
    layer1_from_msg_id: int | None
    summary_upto_msg_id: int | None
    demoted: bool
    turns_moved: int
    trigger_summary: bool
    summary_from_msg_id: int | None
    summary_upto_target: int | None
    overflow: bool


def message_db_id(message: BaseMessage) -> int | None:
    """从 `additional_kwargs["db_id"]` 取 MySQL 行 id；没有返回 None。"""
    value = message.additional_kwargs.get("db_id")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_complete_group(messages: Sequence[BaseMessage]) -> bool:
    """问、答、工具回灌都齐了才算一个完整轮次。

    与 ch02 的 `_is_complete_turn` 同口径：只带 tool_calls 的 AI 不是回答；
    ToolMessage 必须对得上某个 tool_call 的 id。半轮不能进分层，否则
    层 1 会拿到一个悬空 tool_call，下一轮喂上游就是协议违规。
    """
    if not messages or not isinstance(messages[0], HumanMessage):
        return False
    last = messages[-1]
    if not isinstance(last, AIMessage) or last.tool_calls:
        return False

    pending: set[str] = set()
    for message in messages[1:]:
        if isinstance(message, AIMessage):
            if message is not last and not message.tool_calls:
                return False
            pending.update(call["id"] for call in message.tool_calls)
        elif isinstance(message, ToolMessage):
            if not pending:
                return False
            pending.discard(message.tool_call_id)
        else:
            return False
    return not pending


def split_turn_groups(messages: Sequence[BaseMessage]) -> list[TurnGroup]:
    """按 HumanMessage 起点切完整轮次；孤儿/残缺组跳过并 warning。"""
    groups: list[TurnGroup] = []
    current: list[BaseMessage] = []

    def flush() -> None:
        nonlocal current
        if not current:
            return
        if _is_complete_group(current):
            ids = [message_db_id(message) for message in current]
            if any(value is None for value in ids):
                raise ValueError(
                    "消息缺少 additional_kwargs['db_id']，无法按 MySQL id 分层"
                )
            groups.append(
                TurnGroup(
                    messages=list(current),
                    start_id=ids[0],  # type: ignore[arg-type]
                    end_id=ids[-1],  # type: ignore[arg-type]
                )
            )
        else:
            logger.warning(
                "跳过不完整轮次：start=%s messages=%d",
                type(current[0]).__name__,
                len(current),
            )
        current = []

    for message in messages:
        if isinstance(message, HumanMessage):
            flush()
            current = [message]
        elif not current:
            logger.warning("跳过孤儿消息：%s", type(message).__name__)
        else:
            current.append(message)
    flush()
    return groups


def split_layers(
    messages: Sequence[BaseMessage],
    *,
    summary_upto_msg_id: int | None,
    layer1_from_msg_id: int | None,
) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """按锚点切出 (层 1 raw, 层 2 raw)。

    已进摘要的组直接跳过；`layer1_from is None` 时全部是层 1。
    """
    groups = split_turn_groups(messages)
    layer1: list[BaseMessage] = []
    layer2: list[BaseMessage] = []
    for group in groups:
        if (
            summary_upto_msg_id is not None
            and group.start_id <= summary_upto_msg_id
        ):
            continue
        if layer1_from_msg_id is None or group.start_id > layer1_from_msg_id:
            layer1.extend(group.messages)
        else:
            layer2.extend(group.messages)
    return layer1, layer2


def shorten_layer2(
    messages: Sequence[BaseMessage], *, assistant_prefix_chars: int
) -> list[BaseMessage]:
    """层 2 半压：用户原话不动，客服答复留前缀，工具结果换一行标识。"""
    shortened: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            shortened.append(message)
        elif isinstance(message, AIMessage):
            text = message.text if isinstance(message.content, str) else str(
                message.content
            )
            if len(text) > assistant_prefix_chars:
                text = text[:assistant_prefix_chars] + "…"
            shortened.append(
                AIMessage(
                    text,
                    tool_calls=list(message.tool_calls or []),
                    additional_kwargs=dict(message.additional_kwargs),
                    id=message.id,
                )
            )
        elif isinstance(message, ToolMessage):
            size = len(message.content) if isinstance(message.content, str) else len(
                str(message.content)
            )
            shortened.append(
                ToolMessage(
                    f"[工具结果已省略：约 {size} 字]",
                    tool_call_id=message.tool_call_id,
                    additional_kwargs=dict(message.additional_kwargs),
                    id=message.id,
                )
            )
        else:
            shortened.append(message)
    return shortened


def _flatten(groups: Sequence[TurnGroup]) -> list[BaseMessage]:
    return [message for group in groups for message in group.messages]


def plan_layers(
    messages: Sequence[BaseMessage],
    *,
    summary_upto_msg_id: int | None,
    layer1_from_msg_id: int | None,
    layer1_budget: int,
    layer2_budget: int,
    min_raw_turns: int,
    assistant_prefix_chars: int,
) -> LayerPlan:
    """规划层 1/层 2，必要时把最老完整轮次降级到层 2。

    降级只改 `layer1_from_msg_id`（最后移出组的 end_id），不搬正文。
    `min_raw_turns` 是层 1 的保底；最后一组仍超预算时保留并置
    `overflow=True`，绝不拆组。
    """
    groups = split_turn_groups(messages)

    effective_layer1_from = layer1_from_msg_id
    if (
        summary_upto_msg_id is not None
        and layer1_from_msg_id is not None
        and summary_upto_msg_id >= layer1_from_msg_id
    ):
        logger.warning(
            "锚点非法：summary_upto=%s >= layer1_from=%s，按层2为空处理",
            summary_upto_msg_id,
            layer1_from_msg_id,
        )
        effective_layer1_from = summary_upto_msg_id

    layer2_groups: list[TurnGroup] = []
    layer1_groups: list[TurnGroup] = []
    for group in groups:
        if (
            summary_upto_msg_id is not None
            and group.start_id <= summary_upto_msg_id
        ):
            continue
        if (
            effective_layer1_from is None
            or group.start_id > effective_layer1_from
        ):
            layer1_groups.append(group)
        else:
            layer2_groups.append(group)

    layer1_tokens_before = estimate_messages_tokens(_flatten(layer1_groups))
    moved: list[TurnGroup] = []
    remaining = list(layer1_groups)
    layer1_tokens = layer1_tokens_before
    keep_at_least = max(0, min_raw_turns)

    while layer1_tokens > layer1_budget and len(remaining) > keep_at_least:
        moved.append(remaining.pop(0))
        layer1_tokens = estimate_messages_tokens(_flatten(remaining))

    if moved:
        effective_layer1_from = moved[-1].end_id

    overflow = layer1_tokens > layer1_budget
    layer2_raw = _flatten(layer2_groups) + _flatten(moved)
    layer2_messages = shorten_layer2(
        layer2_raw, assistant_prefix_chars=assistant_prefix_chars
    )
    layer2_tokens = estimate_messages_tokens(layer2_messages)
    trigger_summary = (
        bool(layer2_raw)
        and effective_layer1_from is not None
        and layer2_tokens > layer2_budget
    )

    return LayerPlan(
        layer1_messages=_flatten(remaining),
        layer2_messages=layer2_messages,
        layer2_raw_messages=layer2_raw,
        layer1_tokens=layer1_tokens,
        layer2_tokens=layer2_tokens,
        layer1_tokens_before=layer1_tokens_before,
        layer1_from_msg_id=effective_layer1_from,
        summary_upto_msg_id=summary_upto_msg_id,
        demoted=bool(moved),
        turns_moved=len(moved),
        trigger_summary=trigger_summary,
        summary_from_msg_id=(
            message_db_id(layer2_raw[0]) if layer2_raw else None
        ),
        summary_upto_target=effective_layer1_from if trigger_summary else None,
        overflow=overflow,
    )


def render_history_window(
    messages: Sequence[BaseMessage], *, limit: int
) -> tuple[str, int]:
    """渲染指代/意图共用的滑窗：只留 Human/AI 非空正文，不含工具。

    先过滤再取尾部 limit 条；返回 `(文本, 条数)`，条数是真正渲染的
    Human/AI 条数，不是原始消息数。
    """
    entries: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            text = message.text.strip()
            if text:
                entries.append(f"用户：{text}")
        elif isinstance(message, AIMessage):
            if message.tool_calls:
                continue
            text = message.text.strip()
            if text:
                entries.append(f"客服：{text}")

    if limit > 0:
        entries = entries[-limit:]
    else:
        entries = []
    return "\n".join(entries), len(entries)
