"""ch10 17 类权威主题类目表（全系统唯一来源）。

造题 Prompt、预标 Prompt、训练标签顺序、推理服务后处理、分布 API 与前端顺序
全部从本模块取；不允出现第二份类目表。改类目名/增删类目必须重训重导出。
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class TopicCategory:
    name: str
    boundary: str


TAXONOMY: tuple[TopicCategory, ...] = (
    TopicCategory(
        "退换货",
        "提出退货、换货或退款诉求（含「不想买了」「买错了」「七天无理由」）；"
        "字面有退/换/退款诉求就打，同时提到尺码、质量等原因也照打",
    ),
    TopicCategory(
        "物流",
        "发货时间、快递公司、配送方式、物流轨迹、派送、签收状态；只管「货怎么走」，"
        "费用归运费；退换货语境里顺带说「还没签收」不算物流诉求",
    ),
    TopicCategory(
        "尺码",
        "尺码表、选码建议、偏大偏小、合不合身、买大了/买小了；"
        "字面出现大小/码数问题就打，即使同时要退货",
    ),
    TopicCategory(
        "发票",
        "开票、发票类型、抬头税号、补开/换开、电子发票、专票",
    ),
    TopicCategory(
        "质量问题",
        "收到的商品破损、瑕疵、变质、少件、发错货、与描述不符、过期；"
        "诉求是「修/保修」时归保修维修",
    ),
    TopicCategory(
        "运费",
        "运费/邮费/快递费、包邮吗、退货运费谁承担、运费怎么算；只管「钱」，物流走向归物流",
    ),
    TopicCategory(
        "优惠活动",
        "优惠券、满减、折扣、促销活动、以旧换新、活动规则；买贵了补差价归价保",
    ),
    TopicCategory(
        "价保",
        "买后降价、申请保价/补差价（价格保护）；与优惠活动分开：价保是补差价，优惠活动是券和满减",
    ),
    TopicCategory(
        "支付",
        "支付方式（花呗、分期、微信、支付宝、数字人民币、货到付款）、支付失败、扣款问题",
    ),
    TopicCategory(
        "订单修改",
        "改地址/收货人/电话、改订单里的颜色尺码、取消订单、合并或拆单",
    ),
    TopicCategory(
        "库存补货",
        "有没有货、是否在售（「你们有卖 X 吗」）、缺货、断码、什么时候补货/到货",
    ),
    TopicCategory(
        "商品信息",
        "参数、规格、型号、功能、材质、价格、保质期、适用对象、有什么产品；"
        "问「有没有 5kg 装」归这里，问「有没有货/何时到」归库存补货",
    ),
    TopicCategory(
        "保修维修",
        "保修期限/范围、申请维修/返修/送修、过保维修；「坏了能不能修/保修」归这里，"
        "收到即坏/破损归质量问题",
    ),
    TopicCategory(
        "账号",
        "注册、登录、密码、换绑手机、实名认证、账号冻结/注销",
    ),
    TopicCategory(
        "会员积分",
        "会员等级与权益、积分获取、积分兑换、积分抵扣（「积分能抵运费吗」同时打运费）",
    ),
    TopicCategory(
        "评价",
        "晒单、评价、追评、差评、修改评价、评价有礼",
    ),
    TopicCategory(
        "其他",
        "以上 16 类都不涉及的诉求（闲聊、站外问题、纯问候）；只要命中任一具体类目就不打其他",
    ),
)

LABELS: tuple[str, ...] = tuple(category.name for category in TAXONOMY)
LABEL_INDEX: dict[str, int] = {name: index for index, name in enumerate(LABELS)}
OTHER = "其他"
_OTHER_INDEX = LABEL_INDEX[OTHER]


def render_taxonomy() -> str:
    """把 17 类与边界说明渲染成 Prompt 用的编号清单。"""
    return "\n".join(
        f"{index}. {category.name}：{category.boundary}"
        for index, category in enumerate(TAXONOMY, start=1)
    )


def sort_labels(labels: Iterable[str]) -> list[str]:
    """去重并按权威顺序排序；未知标签抛 ValueError。"""
    if isinstance(labels, (str, bytes)):
        raise ValueError("labels 必须是标签序列，不能是单个字符串")
    unknown = [label for label in labels if label not in LABEL_INDEX]
    if unknown:
        raise ValueError(f"未知类目：{unknown}")
    return sorted(set(labels), key=LABEL_INDEX.__getitem__)


def validate_labels(labels: Iterable[str]) -> list[str]:
    """规范化并校验标签：非空、17 类之一、其他不与具体类目共存。"""
    canonical = sort_labels(labels)
    if not canonical:
        raise ValueError("labels 不能为空")
    if OTHER in canonical and len(canonical) > 1:
        raise ValueError("「其他」只能单独出现，不能与具体类目共存")
    return canonical


def predict_labels(
    probabilities: Mapping[str, float], threshold: float = 0.5
) -> list[str]:
    """把 17 类概率转成规范化标签列表（spec §7.3 四条规则）。"""
    if not probabilities:
        raise ValueError("概率表为空")
    selected = [
        name
        for name in LABELS
        if name in probabilities and float(probabilities[name]) >= threshold
    ]
    if not selected:
        best = max(LABELS, key=lambda name: float(probabilities.get(name, 0.0)))
        selected = [best]
    if OTHER in selected and len(selected) > 1:
        selected = [name for name in selected if name != OTHER]
    return selected


def to_multihot(labels: Iterable[str]) -> list[float]:
    """17 维 multi-hot（训练标签）；未知标签抛 ValueError。"""
    canonical = sort_labels(labels)
    vector = [0.0] * len(LABELS)
    for label in canonical:
        vector[LABEL_INDEX[label]] = 1.0
    return vector
