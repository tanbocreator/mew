"""ch10 确定性文本清洗规则：脱敏 + 格式规范化（离线管道与推理服务共用）。

线上推理与训练文本都经过同一函数，保证 `[订单号]` 这类占位符在两边一致，
不产生分布漂移。
"""

import re

# 推理服务与批处理共用的上限（批处理发送前截断/裁剪，保证不会触发服务 400）
MAX_BATCH_SIZE = 64
MAX_TEXT_CHARS = 512

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_FULLWIDTH_ALNUM = {
    code: code - 0xFEE0
    for code in (
        *range(0xFF10, 0xFF1A),  # ０-９
        *range(0xFF21, 0xFF3B),  # Ａ-Ｚ
        *range(0xFF41, 0xFF5B),  # ａ-ｚ
    )
}

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_BANK_CARD_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")
_ORDER_PREFIX_RE = re.compile(r"(订单\s*[:：#]?\s*)\d{4,}")
_ORDER_STANDALONE_RE = re.compile(r"(?<!\d)\d{6,}(?!\d)")


def normalize_format(text: str) -> str:
    """去零宽字符、全角字母数字转半角、空白折叠单空格、去首尾空白。"""
    text = _ZERO_WIDTH_RE.sub("", text)
    text = text.translate(_FULLWIDTH_ALNUM)
    return _WHITESPACE_RE.sub(" ", text).strip()


def mask_pii(text: str) -> str:
    """按固定顺序把手机号/身份证/邮箱/银行卡/订单号替换成占位符。"""
    text = _EMAIL_RE.sub("[邮箱]", text)
    text = _ID_CARD_RE.sub("[身份证号]", text)
    text = _PHONE_RE.sub("[手机号]", text)
    text = _BANK_CARD_RE.sub("[银行卡号]", text)
    text = _ORDER_PREFIX_RE.sub(r"\1[订单号]", text)
    text = _ORDER_STANDALONE_RE.sub("[订单号]", text)
    return text


def clean_rules(text: str) -> str:
    """确定性清洗：先规范格式再脱敏（幂等）。"""
    return mask_pii(normalize_format(text))
