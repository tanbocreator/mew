"""工具结果格式化（ch08 spec §7）。

执行引擎统一把工具结果拍成模型能直接用的文本：内置工具原样返回；MCP
工具优先取 `ToolMessage.artifact["structured_content"]`，用注册的
formatter 挑字段、把内部枚举码翻成人话；没有专用 formatter 的新工具走
默认 JSON 序列化——**中文不转义**，否则模型读到的是 `\\u732b` 这种噪音。

格式化发生在截断与审计之前：模型与审计看到的是同一份文本。
"""

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import ToolMessage

from app.tools.spec import ToolSpec

Formatter = Callable[[dict | None, str], str]

_FORMATTERS: dict[str, Formatter] = {}


def register_formatter(name: str) -> Callable[[Formatter], Formatter]:
    """按工具名挂一个 formatter；后注册覆盖先注册。"""

    def decorator(func: Formatter) -> Formatter:
        _FORMATTERS[name] = func
        return func

    return decorator


def as_text(content: Any) -> str:
    """把工具返回内容拍成字符串；dict/list 走 JSON，中文不转义。"""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, default=str)


def _parse_content(content: Any) -> tuple[Any | None, str | None]:
    """从字符串或 MCP 内容块列表里取出文本，并尝试解析成 JSON 对象。

    FastMCP 对返回 `dict` 的工具会把结果序列化成文本块（`artifact` 为空），
    所以没有 `structured_content` 时要能从文本 JSON 解析回对象，否则
    formatter 只能拿到字符串、默认输出还会带上一层 `type: text` 外壳。
    """
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        text = "\n".join(parts)
    else:
        return None, None
    if text.strip().startswith(("{", "[")):
        try:
            return json.loads(text), text
        except ValueError:
            pass
    return None, text


def format_result(spec: ToolSpec, message: ToolMessage) -> str:
    """按工具来源与注册的 formatter 格式化一次结果。"""
    text = as_text(message.content)
    if spec.source == "builtin":
        return text

    structured = None
    artifact = getattr(message, "artifact", None)
    if isinstance(artifact, dict):
        structured = artifact.get("structured_content")
    if structured is None:
        parsed, parsed_text = _parse_content(message.content)
        if parsed is not None:
            structured = parsed
        if parsed_text is not None:
            text = parsed_text

    formatter = _FORMATTERS.get(spec.name)
    if formatter is not None:
        return formatter(structured, text)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False, default=str)
    return text


# ── 三个业务 MCP 工具的 formatter（ch08 spec §7）─────────────────────────
# 只挑回答用得上的字段；内部枚举码翻成人话；没拿到结构化对象时退回文本。

_LOGISTICS_STATUS = {
    "PICKED_UP": "已揽收",
    "SORTING": "到达分拣中心",
    "IN_TRANSIT": "运输中",
    "DELIVERING": "派送中",
    "SIGNED": "已签收",
}
_WARRANTY_STATUS = {"IN_WARRANTY": "在保", "EXPIRED": "已过保"}
_RETURN_STAGE = {
    "APPLIED": "已申请",
    "REVIEWING": "审核中",
    "RECEIVED": "已收货",
    "REFUNDING": "退款中",
    "COMPLETED": "已完成",
}


@register_formatter("query_logistics")
def _format_logistics(structured: dict | None, text: str) -> str:
    if not isinstance(structured, dict):
        return text
    order_id = structured.get("order_id") or ""
    tracking = structured.get("tracking_no") or "—"
    lines = [f"订单 {order_id} 物流轨迹（快递单号 {tracking}）："]
    for index, trace in enumerate(structured.get("traces") or [], 1):
        code = trace.get("status_code")
        label = _LOGISTICS_STATUS.get(code, str(code or ""))
        lines.append(f"{index}. {trace.get('time', '')} {label}")
    return "\n".join(lines)


@register_formatter("query_warranty")
def _format_warranty(structured: dict | None, text: str) -> str:
    if not isinstance(structured, dict):
        return text
    code = structured.get("warranty_code")
    status = _WARRANTY_STATUS.get(code, str(code or ""))
    category = structured.get("category") or "该商品"
    until = structured.get("warranty_until") or "—"
    order_id = structured.get("order_id") or ""
    return (
        f"订单 {order_id} 的「{category}」在保状态：{status}"
        f"（保修截止 {until}）。"
    )


@register_formatter("query_return_progress")
def _format_return_progress(structured: dict | None, text: str) -> str:
    if not isinstance(structured, dict):
        return text
    code = structured.get("stage_code")
    stage = _RETURN_STAGE.get(code, str(code or ""))
    order_id = structured.get("order_id") or ""
    return_no = structured.get("return_no") or "—"
    submitted = structured.get("submitted_at") or "—"
    updated = structured.get("updated_at") or "—"
    return (
        f"订单 {order_id} 的退货单 {return_no} 当前进度：{stage}"
        f"（提交于 {submitted}，最近更新 {updated}）。"
    )
