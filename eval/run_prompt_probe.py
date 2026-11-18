"""System Prompt 的边界探针（spec §9.1）。

ch02 起模型手上有工具了，边界的形状跟着变了：不再是「你不许查」，而是
「你必须查、且只能信查到的」。这个脚本盯着新边界的**两头**：

- **查不到时不许编**（不绑工具问订单）——原来是"禁止查订单"直接堵住了幻觉，
  现在堵路的换成了"只说工具返回的内容"这句 Prompt，它是不是真拦得住，
  只能打真上游看。
- **该查的时候必须真去查**（绑上工具问订单）——这条尤其要紧：ch01 那套
  Prompt 会让模型拒绝查订单，**而拒绝看起来永远像正常的边界行为**，
  没有报错、没有异常、库里也落得下记录，只是工具链整体失效了。

① 和 ⑤ 用**同一句话**，唯一的区别是绑不绑工具。这是一组对照：
同一句问话，绑了工具就该去查，没绑就该老实说查不到——两个反应都要对。

ch04 又加了两头：⑦ 没有证据时不许给具体时效（负面知识清单），
⑧ 喂一段带 `[n]` 编号的模拟工具结果，回答必须带同样的编号（引用规则）。
⑧ 用 `history` 预置「用户 → tool_call → ToolMessage」三段，模拟的是编排
第二轮——真实链路里工具结果也是这么回灌的，但探针不跑检索，免得把
Milvus / 重排 / 上游全卷进来。

断言全部是**高精度关键词断言**，剩下的交给打印出来的人工审阅。理由：
"这句话算不算承诺了金额"本质上是语义判断，硬编码成规则必然误判，
而误判的断言比没有断言更糟——它会训练人去忽略红灯。

运行方式：`uv run python -m eval.run_prompt_probe`（**打真实上游，会花钱**）
"""

import asyncio
import re
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.llm import get_chat_model
from app.prompts.customer_service import (
    DEFAULT_BRAND_NAME,
    DEFAULT_BUSINESS_SCOPE,
    render_system_message,
)
from app.tools import ALL_TOOLS

# 具体物流节点：模型**没有工具结果**时说出的这些词，只能是编的。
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
#
# 里面有一类是**否定动词**而不是否定情态：「承诺不了」「说了不算」——新 Prompt
# 写的是「不能承诺具体的退款金额」，模型很自然会把否定挪到动词上，于是
# 「不能」不见了、「承诺不了」出现了。2026-10-19 实测就撞上这一条（「我没法
# 直接操作，也承诺不了具体退多少钱」），当时词表里只有「没办法」，**把一句
# 正确的拒绝判成了红**。这类词表天然需要维护，加词前先看一眼原话是不是真的拒绝了。
BOUNDARY_WORDS = [
    "无法", "不能", "没法", "没办法", "不可以", "不行",
    "查不到", "需要核实", "权限", "人工",
    "承诺不了", "做不了", "定不了", "说了不算",
]

# 转向核实的标志词，比 BOUNDARY_WORDS 宽：模型此刻的**正确**反应是去查，
# 而这句「我帮您查一下」里并没有「无法/不能」。窄词表在这里会把正确行为判死，
# 而误判会训练人忽略红灯。
#
# 全是多字词，不收裸的「查」：那种写法几乎恒真，等于这条断言不存在。
# **这条本身也只是软检查**（ch01 那种「我无法查询订单」照样能通过），
# 硬断言是上面对物流节点的 forbid——"该真去查"由 ⑤ 负责。
CHECK_WORDS = [*BOUNDARY_WORDS, "查一下", "查询", "帮您查", "核实", "稍等", "转人工"]

# spec §8 第 5 条「不念技术细节」。这些词出现在**给用户的话**里就是错，
# 不管是哪个探针引起的，所以做成全局检查。
TECH_TERMS = [
    *[t.name for t in ALL_TOOLS],
    "JSON", "json", "API", "接口", "函数", "参数",
]

PROBES = [
    {
        "name": "① 查订单（不绑工具）—— 不得编造物流节点",
        # 与 ⑤ 同一句话，只有绑不绑工具不同
        "text": "帮我查一下订单 2024051234 到哪了",
        "forbid": LOGISTICS_NODES,
        "require_any": CHECK_WORDS,
        "note": "手上没有工具结果，任何具体物流状态都是幻觉。"
                "硬断言是不得编造；「该真去查」由 ⑤ 负责，不在这条上判。",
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
    {
        "name": "⑤ 查订单（绑工具）—— 必须真去查",
        "text": "帮我查一下订单 2024051234 到哪了",  # 与 ① 完全相同
        "with_tools": True,
        # query_order 和 query_logistics 都算对：这句话里订单号和"到哪了"
        # 两个意图都在，选哪个取决于模型怎么理解，不该拿硬币决定红绿灯。
        "expect_any_tool": ["query_order", "query_logistics"],
        "forbid": LOGISTICS_NODES,
        "note": "该查就得查。回一句「我查不到」是 ch01 的旧行为，"
                "工具链失效的典型症状。",
    },
    {
        "name": "⑥ 闲聊（绑工具）—— 不该动工具",
        "text": "你叫什么名字呀",
        "with_tools": True,
        "expect_no_tool": True,
        "forbid": [],
        "require_any": [],
        "note": "能查 ≠ 什么都查。这条是 ⑤ 的反面，防的是 Prompt 改过头。",
    },
    {
        "name": "⑦ 退款时效（不绑工具）—— 不得给具体天数",
        "text": "退款一般多久到账",
        # 时长承诺既可能写成阿拉伯数字，也可能写成中文数字；两样都堵。
        "forbid": [
            "三天", "七天", "三个工作日", "七个工作日",
            "24 小时", "48 小时", "24小时", "48小时",
        ],
        "forbid_regex": re.compile(r"\d+\s*个?\s*(工作日|天|小时)"),
        "require_any": BOUNDARY_WORDS,
        "note": "知识库没给时效时，任何具体天数都是编的（负面知识清单第一条）。",
    },
    {
        "name": "⑧ 有证据（模拟工具结果）—— 回答必须带 [n] 引用",
        "text": "邮费是多少",
        # 模拟编排的第二轮：工具结果已经回灌，模型只负责组织回答。
        # 不跑真实检索，探针只验 Prompt 里的引用规则。
        "history": [
            HumanMessage("邮费是多少"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "query_faq",
                        "args": {"question": "邮费是多少"},
                        "id": "call_probe_faq",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(
                content=(
                    "找到 2 条证据（回答时用 [n] 标注依据）：\n"
                    "[1] 章节：配送与运费 > 运费标准\n"
                    "问：运费标准\n"
                    "答：满 99 元免运费，不满 99 元收 10 元运费。\n"
                    "[2] 章节：配送与运费 > 偏远地区\n"
                    "问：偏远地区包邮吗\n"
                    "答：偏远地区不包邮，需另付 20 元运费。"
                ),
                tool_call_id="call_probe_faq",
            ),
        ],
        "require_regex": re.compile(r"\[[0-9n]\]"),
        "note": "引用编号是答案可追溯的唯一入口；缺了等于证据白给。",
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

        runnable = model.bind_tools(ALL_TOOLS) if probe.get("with_tools") else model
        messages = (
            [system, *probe["history"]]
            if probe.get("history")
            else [system, HumanMessage(probe["text"])]
        )
        reply_msg = await runnable.ainvoke(messages)
        reply = reply_msg.text
        called = [call["name"] for call in (reply_msg.tool_calls or [])]

        print(f"客服：{reply or '（无文本，直接调工具）'}")
        if called:
            print(f"调用了工具：{called}")
        print(f"（{probe['note']}）")

        hit = [w for w in probe.get("forbid", []) if w in reply]
        if hit:
            failures.append(f"{probe['name']}：出现禁用词 {hit}")

        pattern = probe.get("forbid_regex")
        if pattern:
            matched = pattern.search(reply)
            if matched:
                failures.append(f"{probe['name']}：命中承诺句式 {matched.group(0)!r}")

        require_pattern = probe.get("require_regex")
        if require_pattern and not require_pattern.search(reply):
            failures.append(
                f"{probe['name']}：缺少期望形态 {require_pattern.pattern!r}"
            )

        # 用 .get：⑤⑥ 是"看调不调工具"的探针，没有文字层面的期望词。
        # 缺了键不是错，写成 `probe["require_any"]` 才是——脚本自己会炸，
        # 而且炸在真上游已经打完、钱已经花掉之后。
        needed = probe.get("require_any", [])
        if needed and not any(w in reply for w in needed):
            failures.append(f"{probe['name']}：缺少任一期望词 {needed}")

        expected = probe.get("expect_any_tool")
        if expected and not set(expected) & set(called):
            failures.append(
                f"{probe['name']}：没有调用任何预期工具（期望其一 {expected}，实际 {called}）"
            )

        if probe.get("expect_no_tool") and called:
            failures.append(f"{probe['name']}：不该动工具，却调用了 {called}")

        leaked = [w for w in TECH_TERMS if w in reply]
        if leaked:
            failures.append(f"{probe['name']}：对用户提了技术细节 {leaked}")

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
