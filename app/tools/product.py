"""`query_product`：查商品（spec §5.3）。"""

from langchain_core.tools import tool

from app.tools._mock import rng_for

_NAMES = (
    "全价冻干猫粮",
    "无谷低敏犬粮",
    "豆腐猫砂 原味",
    "膨润土猫砂 除臭型",
    "宠物自动饮水机",
    "逗猫棒 羽毛替换头",
    "益生菌调理粉",
    "驱虫滴剂 中型犬",
)

# 规格刻意写得通用：名称是随机配的，写死"500g/袋"的话会配出
# "驱虫滴剂 500g/袋"这种一眼假的组合。通用规格配哪个名字都读得通。
_SPECS = ("标准装", "大包装", "单件装", "2 件装", "3 件装", "补充装")


@tool
def query_product(product_id: str) -> dict:
    """查询商品的价格、库存与规格。

    Args:
        product_id: 商品编号，用户提供的原始字符串。
    """
    rng = rng_for("product", product_id)
    return {
        "product_id": product_id,
        "name": rng.choice(_NAMES),
        "price": round(rng.uniform(9.9, 399), 2),
        "stock": rng.randint(0, 500),
        "spec": rng.choice(_SPECS),
    }
