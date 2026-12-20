"""ch10 主题分类 Prompt：模拟造题 / 错别字清洗 / 多标签预标。

`Field(description=...)` 会进入送给模型的 JSON schema，属于 Prompt 的一部分；
质量由真上游小批 probe 与后续抽审验证，这里只做结构与契约断言。
"""

from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.topics.taxonomy import LABELS, render_taxonomy


class GeneratedQuestions(BaseModel):
    questions: list[str] = Field(
        description="按配额桶生成的用户问题列表，数量等于要求条数，句间不重复，不含标签"
    )


class CleanedItem(BaseModel):
    id: str = Field(description="原样返回输入条目的 id")
    text: str = Field(description="只修正错别字与格式后的文本；没毛病原样返回")


class CleanedBatch(BaseModel):
    items: list[CleanedItem] = Field(description="每个输入条目对应一项，id 齐全")


class PrelabelItem(BaseModel):
    id: str = Field(description="原样返回输入条目的 id")
    labels: list[str] = Field(
        description="照 17 类权威类目表打出的主题标签（中文原名，按类目表顺序）；至少一个；字面几个诉求打几个"
    )


class PrelabelBatch(BaseModel):
    items: list[PrelabelItem] = Field(description="每个输入条目对应一项，id 齐全")


_BOUNDARY_RULES = (
    "四条近邻边界：修归保修维修、退归退换货；运费管钱、物流管货；"
    "价保是补差价、优惠活动是券和满减；商品信息问规格参数、库存补货问有没有货/何时到货。"
)

GENERATE_SYSTEM_PROMPT = f"""你是电商客服知识库的数据构造员。下面是一份 17 类的权威主题类目表（含每类边界说明）：

{render_taxonomy()}

硬规则：
1. 多标签：一句话字面提到几个诉求就打几个标签，一个不多一个不少；「其他」只在不属于任何具体类目时单独出现。你只负责造「真实的用户问题」，不要输出标签。
2. {_BOUNDARY_RULES}
3. 语言像真实买家在客服窗口打字：口语、简短（5–40 字），长短与语气（疑问、着急、客气、省略）多样化，不要重复同一个句式。
4. 不要出现手机号、姓名、地址、身份证等个人隐私信息；需要订单号时用「订单 1001」这种短数字形式。
5. 每条问题必须能明确对应到给定的目标类目（或类目组合），不要模糊到难以判断。
6. 只输出 JSON 对象：{{"questions": ["问题1", "问题2", ...]}}，数量严格等于要求条数，句间不重复。"""

CLEAN_SYSTEM_PROMPT = f"""你是电商客服数据的清洗员，只修正错别字和明显格式问题。

常见主题词（修正错别字时参考，不要输出标签）：{'、'.join(LABELS)}

规则：
1. 只修正明显错别字（例：「退获」→「退货」）、重复标点、多余空格或全半角混用；
2. 不得改变原意，不得增删或改写用户诉求，不得补全缺失信息，不得把口语改成书面语；
3. 没有错别字或格式问题就原样返回；
4. 主题边界参考（只用于判断主题词是否写错，不改动诉求）：{_BOUNDARY_RULES}
5. 保留订单号或占位符（如「订单 1001」「[订单号]」）不动；
6. 只输出 JSON：{{"items": [{{"id": "原 id", "text": "清洗后文本"}}]}}，每条输入都要有一项，id 原样返回。"""

LABEL_SYSTEM_PROMPT = f"""你是电商客服问题的多标签主题标注员。根据下面的 17 类权威类目表及边界说明，给每条问题打主题标签：

{render_taxonomy()}

硬规则：
1. 多标签：按句子字面提到的诉求打标签，一个不多一个不少。示例：
   - 「买大了想退」→ 退换货, 尺码（退货诉求 + 尺码问题）
   - 「邮费太贵了，会员积分能不能抵运费」→ 运费, 会员积分
   - 「订单 1001 能退吗？驱虫滴剂 中型犬 还没签收，想退货退款」→ 退换货（退货退款诉求；「还没签收」只是背景，不单独打物流）
2. 「其他」只能单独出现：只要命中任一具体类目就不得包含「其他」；闲聊、站外问题、纯问候才打「其他」。
3. {_BOUNDARY_RULES}
4. 只输出类目标签，不输出理由；标签必须是 17 类的中文原名，按类目表顺序排列。
5. 只输出 JSON：{{"items": [{{"id": "原 id", "labels": ["标签1", "标签2"]}}]}}，每个输入 id 都要出现。"""


def render_generate_input(
    bucket: str, hint_labels: Sequence[str], count: int
) -> str:
    labels_text = "、".join(hint_labels) if hint_labels else "（自定）"
    return (
        f"请生成 {count} 条用户问题。\n"
        f"配额桶：{bucket}\n"
        f"目标类目：{labels_text}\n"
        f"要求：严格输出 {count} 条，句间不重复，只出问题不出标签。"
    )


def render_clean_input(items: Sequence[tuple[str, str]]) -> str:
    lines = [
        "请清洗下面每条文本（只改错别字和格式，不改意思）：",
        *[f"[{item_id}] {text}" for item_id, text in items],
    ]
    return "\n".join(lines)


def render_label_input(items: Sequence[tuple[str, str]]) -> str:
    lines = [
        "请给下面每条问题打主题标签：",
        *[f"[{item_id}] {text}" for item_id, text in items],
    ]
    return "\n".join(lines)
