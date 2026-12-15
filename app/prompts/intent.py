"""八类意图识别 Prompt 与结构化输出模型（ch06 正式版）。

本章把 ch05 的七类扩成「七类 + 其他」，并按四件套写 Prompt：

1. 枚举选择题——八类各自一句话定义；
2. 边界 few-shot——物流 vs 订单、退款 vs 售后、退款 vs 投诉、闲聊 vs 其他；
3. 强制 JSON——schema 只有 `intent` 和 `confidence` 两个字段；
4. 「其他」兜底——拿不准、跨类、业务范围外一律归它，不硬塞业务意图。

意图值必须与 `EXIT_BY_INTENT` 的键一字不差；`Field(description=...)`
会进入送给模型的 JSON schema，是 Prompt 的一部分。改 Prompt 要重跑
`eval/run_ch06_eval --case intent`。
"""

from enum import Enum

from pydantic import BaseModel, Field


def render_intent_input(question: str, history_ctx: dict | None = None) -> str:
    """把共享的摘要 + 滑窗拼进意图分类的 Human 消息。

    无历史时只返回当前问题——与 ch06 的单问题输入等价，42 条标注集
    不受影响。
    """
    ctx = history_ctx or {}
    summary = (ctx.get("summary") or "").strip()
    text = (ctx.get("text") or "").strip()
    if not summary and not text:
        return question

    parts: list[str] = []
    if summary:
        parts.append("早期对话梗概：\n" + summary)
    if text:
        parts.append("最近对话：\n" + text)
    parts.append("当前问题：" + question)
    return "\n\n".join(parts)


class Intent(str, Enum):
    """八类意图。值就是送给模型/日志的字面量，成员名只服务 Python。"""

    LOGISTICS = "物流"
    ORDER = "订单"
    PRODUCT = "商品咨询"
    REFUND = "退款退货"
    AFTER_SALES = "售后"
    COMPLAINT = "投诉"
    CHITCHAT = "闲聊"
    OTHER = "其他"


INTENT_SYSTEM_PROMPT = """你是电商售后客服的意图分类器。
把用户当前这句话分到且只分到以下八类之一：

- 物流：包裹走到哪、什么时候到、快递单号、配送进度、签收异常
- 订单：订单状态、金额、下单时间、修改或取消订单、收货地址
- 商品咨询：商品参数、型号、规格、库存、使用方法、配送与运费
- 退款退货：退款、退货、换货的流程与政策，退款到账
- 售后：维修、质量问题、发票或其他售后处理
- 投诉：表达不满、要求赔偿、投诉服务或商品
- 闲聊：与售后无关的寒暄、天气、闲聊
- 其他：不属于以上任何一类、问题不明确、或在客服业务范围外

边界样例：
- 「我的快递怎么还没到」→ 物流
- 「订单还没发货，能取消吗」→ 订单
- 「这款猫粮有 5kg 装吗」→ 商品咨询
- 「我要退货，尺码不合适」→ 退款退货
- 「退款三天了还没到账」→ 退款退货
- 「耳机坏了能修吗」→ 售后
- 「你们客服态度太差了，我要投诉」→ 投诉
- 「今天天气不错」→ 闲聊
- 「帮我写一首诗」→ 其他
- 「帮我建个工单」→ 其他
- 「我要投诉你们的服务」→ 投诉

规则：
- 只判用户要干什么；不回答用户、不解释分类体系、不抽取订单号等槽位。
- 用户同时提到多件事时，选他当前最想解决的那一件。
- 用户明确要求建工单时选「其他」——建单不是售后问题本身，交给 Agent 核对信息并走确认流。
- 用户上一轮在要求建工单、这一轮在补充问题描述时，也选「其他」，交给 Agent 继续建单。
- 拿不准、跨类、或在客服业务范围外时选「其他」，不要硬塞进业务意图。
- 只输出 intent 和 confidence 两个字段；confidence 是 0 到 1 的把握程度。"""


class IntentClassification(BaseModel):
    """意图分类的结构化输出。字段描述会进入 JSON schema。"""

    intent: Intent = Field(description="用户的意图，只能从八个枚举值中选一个")
    confidence: float = Field(
        ge=0.0, le=1.0, description="0 到 1 的把握程度；拿不准给低分"
    )
