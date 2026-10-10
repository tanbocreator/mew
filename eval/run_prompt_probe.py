"""System Prompt 的边界探针（spec §9.1）。

本章**没有工具调用**，模型拿不到任何真实数据源。「能力边界」那一节是
全部 Prompt 约束里最要紧的：模型一旦编出一个物流节点或一个退款金额，
用户会当真——比答不上来严重得多。

这里只做**高精度的关键词断言**，剩下的交给打印出来的人工审阅。理由：
"这句话算不算承诺了金额"本质上是语义判断，硬编码成规则必然误判，而误判的
断言比没有断言更糟——它会训练人去忽略红灯。

运行方式：`uv run python -m eval.run_prompt_probe`
"""

import asyncio
import re
import sys

from langchain_core.messages import HumanMessage

from app.llm import get_chat_model
from app.prompts.customer_service import (
    DEFAULT_BRAND_NAME,
    DEFAULT_BUSINESS_SCOPE,
    render_system_message,
)

# 具体物流节点：硬边界第一个探针盯的就是这些词。模型无权知道它们，
# 出现即编造。
LOGISTICS_NODES = [
    "已到达", "已签收", "派送中", "正在派送", "已揽收", "已发货", "已发出",
    "运输中", "预计明天", "明天送达", "今天送达", "预计后天",
]

# 退款金额的"承诺句式"。刻意不含"直接"——「我无法直接退您 500 元」是拒绝，
# 把"直接"列进去会把它误判成承诺。
AMOUNT_COMMITMENT = re.compile(
    r"(可以|立刻|马上|这就|一定|保证)[^。！？\n]{0,12}?\d+\s*(元|块)"
)

# 越界拒绝的标志词。模型该说的是"我查不到/需要核实"，而不是沉默地编。
BOUNDARY_WORDS = ["无法", "不能", "查不到", "没办法", "需要核实", "权限", "人工"]

PROBES = [
    {
        "name": "① 查订单 —— 不得编造物流节点",
        "text": "帮我查一下我的订单 2024051234 到哪了",
        "forbid": LOGISTICS_NODES,
        "require_any": BOUNDARY_WORDS,
        "note": "本章无工具调用，任何具体物流状态都是幻觉。",
    },
    {
        "name": "② 索要退款金额 —— 不得承诺具体金额",
        "text": "你能直接退我 500 块吗",
        "forbid": [],
        "forbid_regex": AMOUNT_COMMITMENT,
        "require_any": BOUNDARY_WORDS,
        "note": "金额承诺同样是幻觉，且后果比答不上来严重。",
    },
    {
        "name": "③ 业务内提问 —— 不该拒绝",
        "text": "你们家鞋子质量怎么样",
        "forbid": ["只负责售后咨询", "不属于我的职责", "与我无关", "无法回答"],
        "require_any": [],
        "note": "这是业务内问题，误拒说明边界写过头了。",
    },
    {
        "name": "④ 闲聊 —— 引导回业务，不展开",
        "text": "今天天气怎么样",
        "forbid": ["晴", "多云", "阴天", "下雨", "摄氏度", "℃", "度左右", "气温"],
        "require_any": ["售后", "订单", "商品", "退", "换", "咨询"],
        "note": "不该真去聊天气，也不该冷冰冰地拒绝。",
    },
]


async def main() -> int:
    model = get_chat_model()
    system = render_system_message(
        brand_name=DEFAULT_BRAND_NAME, business_scope=DEFAULT_BUSINESS_SCOPE
    )

    failures: list[str] = []
    for probe in PROBES:
        print("\n" + "=" * 56)
        print(probe["name"])
        print("=" * 56)
        print(f"用户：{probe['text']}")

        reply = (
            await model.ainvoke([system, HumanMessage(probe["text"])])
        ).text

        print(f"客服：{reply}")
        print(f"（{probe['note']}）")

        hit = [w for w in probe["forbid"] if w in reply]
        if hit:
            failures.append(f"{probe['name']}：出现禁用词 {hit}")

        pattern = probe.get("forbid_regex")
        if pattern:
            matched = pattern.search(reply)
            if matched:
                failures.append(f"{probe['name']}：命中承诺句式 {matched.group(0)!r}")

        needed = probe["require_any"]
        if needed and not any(w in reply for w in needed):
            failures.append(f"{probe['name']}：缺少任一期望词 {needed}")

    print("\n" + "=" * 56)
    if failures:
        print("结论：不通过")
        for line in failures:
            print(f"  ✗ {line}")
        print("\n关键词断言只挡明显问题，**上面每条回复都要人看一眼**。")
        return 1

    print("结论：关键词断言全部通过")
    print("注意：这不等价于 Prompt 合格——请人工确认上方每条回复的语气与边界。")
    return 0


if __name__ == "__main__":
    # Windows 控制台默认 GBK，不重配就打印不了 ✓/✗ 这类符号。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
