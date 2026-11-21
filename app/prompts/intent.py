"""七类意图识别 Prompt 与结构化输出模型。

本章只做「一次简单 prompt 判七类」，不做指代消解、不做置信度校准。
意图值必须与 `EXIT_BY_INTENT` 的键一字不差；`Field(description=...)`
会进入送给模型的 JSON schema，是 Prompt 的一部分。
"""

from enum import Enum

from pydantic import BaseModel, Field


class Intent(str, Enum):
    """七类意图。值就是送给模型/日志的字面量，成员名只服务 Python。"""

    LOGISTICS = "物流"
    ORDER = "订单"
    PRODUCT = "商品咨询"
    REFUND = "退款退货"
    AFTER_SALES = "售后"
    COMPLAINT = "投诉"
    CHITCHAT = "闲聊"


INTENT_SYSTEM_PROMPT = """你是电商售后客服的意图分类器。
把用户当前这句话分到且只分到以下七类之一：

- 物流：包裹走到哪、什么时候到、快递单号、配送进度
- 订单：订单状态、金额、下单时间、修改或取消订单
- 商品咨询：商品参数、型号、规格、库存、使用方法
- 退款退货：退款、退货、换货的流程与政策
- 售后：维修、质量问题、发票或其他售后处理
- 投诉：表达不满、要求赔偿、投诉服务或商品
- 闲聊：与售后无关的寒暄、天气、闲聊

规则：
- 只输出分类结果，不要回答用户，也不要解释分类体系。
- 用户同时提到多件事时，选他当前最想解决的那一件。
- 拿不准时选「售后」，不要硬塞进「商品咨询」或「投诉」。"""


class IntentClassification(BaseModel):
    """意图分类的结构化输出。字段描述会进入 JSON schema。"""

    intent: Intent = Field(description="用户的意图，只能从七个枚举值中选一个")
    confidence: float = Field(
        ge=0.0, le=1.0, description="0 到 1 的把握程度；拿不准给低分"
    )
    reason: str = Field(description="一句话说明判断依据，不写分析过程")
