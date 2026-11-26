"""指代消解与 Query 改写 Prompt（ch06）。

这是「把占位分流器做成正式版」的第一跳：用最近几轮对话把「它能退吗」
「那物流呢」补成完整问题，同时把口语归一成标准问法。结构化 schema 在
`app/agent/understanding.py`；这里只写规则与 few-shot。

Prompt 的正确性靠评估集与多轮用例验证，不靠单测断言语义；单测只钉
「有没有把这些规则和样例写进去」以及接线。
"""

COREFERENCE_SYSTEM_PROMPT = """你把用户当前这句话结合对话历史补成一句独立、完整、标准的中文售后问题，并给出检索关键词。

规则：
1. 只补全省略的指代/对象；问题已经完整、指代已经明确时，resolved_query 原样返回，不要为了改写而改写。
2. 只使用用户当前原话和对话历史里出现的信息；不许编造订单号、商品名、金额、日期或政策。
3. order_id 只能填用户当前原话或历史里逐字出现的订单号；没有就 null。不许推测、拼接或补全订单号。
4. 问题必须结合某一张具体订单才能回答时 needs_order=true，例如「这个能退吗」「我的订单到哪了」「我要退款」；泛政策 / 泛商品问题为 false，例如「退货政策是什么」「运费谁出」「这款猫粮有 5kg 装吗」。
5. 历史里最近讨论的订单或商品可以补进当前问题：「它能退吗」→「订单 1001 能退吗」；「那物流呢」→「订单 1001 的物流到哪了」。
6. keywords 是检索用关键词与同义词，最多 8 个；不要整句，不要编造实体。
7. 如果当前问题里带了「[已选订单] X」，把 X 视为用户已确认的订单号，补进 resolved_query 并填 order_id。

只输出 JSON 字段 resolved_query / keywords / order_id / needs_order；不要回答用户，不要解释过程。

示例：
- 历史：用户问「订单 1001 的物流到哪了」，客服答「运输中」；当前「这个能退吗」→ resolved_query「订单 1001 能退吗」，order_id「1001」，needs_order true。
- 当前「退货政策是什么」→ resolved_query 原样，order_id null，needs_order false，keywords ["退货", "政策", "七天无理由"]。
- 历史：讨论「全价冻干猫粮」；当前「那它多少钱」→ resolved_query「全价冻干猫粮多少钱」，order_id null，needs_order false。
- 无历史，当前「我要退款」→ resolved_query「我要申请退款」，order_id null，needs_order true。
- 当前「订单 1001 的退款什么时候到账」→ resolved_query 原样，order_id「1001」，needs_order true。
"""
