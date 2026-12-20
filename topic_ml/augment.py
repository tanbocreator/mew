"""ch10 训练集规则式增强：同义词替换 + 句式微调（确定性，标签不变）。

只读训练集；变体若与任何 split 的归一化键碰撞则丢弃。
"""

import random
from collections.abc import Sequence
from typing import Any

from topic_ml.clean import normalize_key

SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("退货", ("退掉", "退回去", "退一下")),
    ("换货", ("换一个", "调换", "换一下")),
    ("退款", ("退钱", "把钱退了")),
    ("邮费", ("运费", "快递费")),
    ("运费", ("邮费", "快递费")),
    ("包邮", ("免邮", "包运费")),
    ("发票", ("票据", "开票凭证")),
    ("开票", ("开发票", "开具发票")),
    ("优惠券", ("券", "代金券")),
    ("满减", ("满额减", "凑单优惠")),
    ("折扣", ("打折", "优惠")),
    ("降价", ("便宜了", "跌价")),
    ("补差价", ("退差价", "补差额")),
    ("价保", ("保价", "价格保护")),
    ("补货", ("到货", "上架")),
    ("缺货", ("断货", "没货")),
    ("库存", ("存货", "余量")),
    ("发货", ("寄出", "发出来")),
    ("快递", ("物流", "包裹")),
    ("物流", ("快递", "配送")),
    ("签收", ("收货", "收到")),
    ("派送", ("配送", "送货")),
    ("尺码", ("码数", "大小")),
    ("偏大", ("大了", "太宽松")),
    ("偏小", ("小了", "太紧")),
    ("保修", ("质保", "保修期")),
    ("维修", ("修理", "返修")),
    ("坏了", ("故障", "出问题")),
    ("破损", ("碎了", "有裂痕")),
    ("瑕疵", ("缺陷", "小毛病")),
    ("发错", ("发错货", "寄错")),
    ("少件", ("漏发", "少发")),
    ("过期", ("临期", "保质期到了")),
    ("支付", ("付款", "付钱")),
    ("花呗", ("蚂蚁花呗", "花呗分期")),
    ("分期", ("分期付款", "分月付")),
    ("货到付款", ("到付", "送上门再付")),
    ("扣款", ("扣钱", "扣费")),
    ("改地址", ("修改地址", "换地址")),
    ("取消订单", ("退单", "不要了取消")),
    ("改订单", ("修改订单", "改一下订单")),
    ("收货人", ("收件人", "收货信息")),
    ("登录", ("登陆", "登入")),
    ("密码", ("口令", "登录密码")),
    ("换绑", ("更换手机号", "改绑")),
    ("账号", ("账户", "帐号")),
    ("注销", ("销户", "注销账号")),
    ("积分", ("会员分", "积分值")),
    ("会员", ("会员卡", "VIP")),
    ("评价", ("评论", "晒单")),
    ("差评", ("投诉评价", "给差评")),
    ("追评", ("追加评价", "追评一下")),
    ("商品信息", ("产品信息", "宝贝详情")),
    ("型号", ("款式", "规格型号")),
    ("规格", ("尺寸规格", "参数")),
    ("材质", ("面料", "材料")),
    ("保质期", ("有效期", "保鲜期")),
    ("什么时候", ("啥时候", "何时")),
    ("怎么办", ("咋办", "怎么处理")),
    ("多少钱", ("啥价", "什么价格")),
    ("可以吗", ("行吗", "能吗")),
    ("请问", ("想问下", "麻烦问下")),
    ("你好", ("您好", "在吗")),
    ("为什么", ("为啥", "怎么回事")),
    ("怎么样", ("如何", "咋样")),
    ("地址", ("收货地址", "收件地址")),
    ("电话", ("手机号", "联系电话")),
    ("活动", ("促销", "优惠活动")),
    ("秒杀", ("抢购", "限时抢")),
    ("以旧换新", ("旧换新", "抵扣换新")),
)

_PREFIXES = ("请问", "你好，", "想问下，", "麻烦问下，")
_EXISTING_PREFIXES = ("请问", "你好，", "你好", "想问下，", "麻烦问下，")
_TAILS = ("呢？", "可以吗？", "怎么弄？")
_MODAL_PAIRS = (
    ("我想", "能不能"),
    ("我要", "我想要"),
    ("能不能", "可以"),
    ("可以", "能不能"),
    ("怎么", "如何"),
    ("多少钱", "啥价"),
    ("为什么", "为啥"),
    ("怎么样", "咋样"),
)


def _op_synonym(text: str, rng: random.Random) -> str:
    applicable = [
        (term, synonyms)
        for term, synonyms in SYNONYMS
        if term in text and synonyms
    ]
    if not applicable:
        return text
    term, synonyms = rng.choice(applicable)
    return text.replace(term, rng.choice(synonyms), 1)


def _op_prefix(text: str, rng: random.Random) -> str:
    for prefix in _EXISTING_PREFIXES:
        if text.startswith(prefix):
            rest = text[len(prefix) :].lstrip("，, ")
            return rest if rest else text
    return rng.choice(_PREFIXES) + text


def _op_tail(text: str, rng: random.Random) -> str:
    for tail in _TAILS:
        if text.endswith(tail):
            rest = text[: -len(tail)].rstrip("，, ")
            return rest if rest else text
    tail = rng.choice(_TAILS)
    if text.endswith(("？", "?")):
        return text[:-1] + tail
    return text + "，" + tail


def _op_modal(text: str, rng: random.Random) -> str:
    pairs = list(_MODAL_PAIRS)
    rng.shuffle(pairs)
    for source, target in pairs:
        if source in text:
            candidate = text.replace(source, target, 1)
            if candidate != text:
                return candidate
    return text


_OPERATIONS = (_op_synonym, _op_prefix, _op_tail, _op_modal)


def augment_text(text: str, rng: random.Random) -> str | None:
    """随机挑一个能改写文本的增强操作；全都不适用返回 None。"""
    if not text or not text.strip():
        return None
    operations = list(_OPERATIONS)
    rng.shuffle(operations)
    for operation in operations:
        candidate = operation(text, rng)
        if candidate and candidate.strip() and candidate != text:
            return candidate
    return None


def augment_training(
    train_records: Sequence[dict[str, Any]],
    forbidden_keys: set[str],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """为每条训练样本确定性产 1 条变体；碰撞/无操作则跳过。不修改入参。"""
    rng = random.Random(seed)
    seen_keys = set(forbidden_keys)
    augmented: list[dict[str, Any]] = []
    summary = {
        "input": len(train_records),
        "generated": 0,
        "skipped_unchanged": 0,
        "skipped_collision": 0,
    }
    for record in train_records:
        text = str(record.get("text", ""))
        candidate = augment_text(text, rng)
        if candidate is None or candidate.strip() == text.strip():
            summary["skipped_unchanged"] += 1
            continue
        key = normalize_key(candidate)
        if not key or key in seen_keys:
            summary["skipped_collision"] += 1
            continue
        seen_keys.add(key)
        augmented.append(
            {
                "id": "aug-" + str(record["id"]),
                "augmented_from": record["id"],
                "text": candidate,
                "labels": list(record.get("labels") or []),
            }
        )
        summary["generated"] += 1
    return augmented, summary
