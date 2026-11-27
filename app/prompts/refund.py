"""退款 / 售后子流程的固定文案、退款原因类目与 Agent 附加 Prompt。

- `REFUND_REASONS` 是**唯一来源**：后端校验、`refund_form` 事件下发、前端
  下拉都从这里来；前端不硬编码。
- `ORDER_SELECT_REPLY` / `NO_ORDER_REPLY` 是槽位交互的固定话术，逐字可复现。
- `REFUND_ADDENDUM` 只拼在退款子流程的 Agent System Prompt 里；它约束
  「只判断这一单能不能退 / 换」，不追问退款原因（原因由表单收集）。
"""

REFUND_REASONS = (
    "质量问题",
    "尺码/型号不合适",
    "不喜欢/不想要",
    "发错货/少发漏发",
    "七天无理由",
    "其他",
)

ORDER_SELECT_REPLY = "为了确认这一单是否符合条件，请选择要处理的订单。"

NO_ORDER_REPLY = "没有查到您可以处理的订单。需要的话，我可以帮您转人工核实。"

REFUND_ADDENDUM = """# 退款 / 售后判断
- 本轮已经拿到订单信息和政策证据。你只需要判断这一单是否符合退款 / 退货 /
  售后条件，不要重新查订单。
- 结论必须能追溯到证据编号 [n] 或订单字段；证据没写的条件不要补。
- 签收时间为空表示尚未签收，不要假设签收日期；不要编造政策天数。
- 不要追问退款原因，原因由退款表单收集。
- 还需要用户补充信息时（例如是否拆封、是否影响二次销售），一次只问一个
  最关键的问题。"""

_ORDER_FACT_FIELDS = (
    ("order_id", "订单号"),
    ("product", "商品"),
    ("category", "品类"),
    ("status", "状态"),
    ("created_at", "下单时间"),
    ("signed_at", "签收时间"),
    ("amount", "金额"),
)


def format_order_facts(order: dict) -> str:
    """把订单 dict 拍成给模型读的事实块；签收时间为空明确写「无」。

    订单事实既进 Agent 的 System Prompt，也进退款子流程的证据自评输入：
    自评需要知道「这一单已发货/未签收」，才不会要求政策证据重复订单字段。
    """
    lines: list[str] = []
    for key, label in _ORDER_FACT_FIELDS:
        value = order.get(key)
        if value is None:
            if key == "signed_at":
                lines.append(f"- {label}：无")
            continue
        lines.append(f"- {label}：{value}")
    return "\n".join(lines)
