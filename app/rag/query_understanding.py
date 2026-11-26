"""查询理解：把口语问题改写为标准问法，并给出检索侧同义词。

两条硬边界：

- **只做检索侧扩展**：keywords 只拼进 BM25 的查询串，绝不参与索引——
  否则同一段知识会以多份文本进向量库，dense 召回反而被稀释。
- **fail-open**：上游超时、报错、返回空 canonical，一律退回原话 + 空
  keywords。改写是锦上添花，不能因为它挂掉就让用户查不到东西。

本模块不缓存：线上每次 `query_faq` 只改写一次即可；评估集的按题缓存
在 `eval/` 那一侧，键里带 `QUERY_PLAN_VERSION`。
"""

import asyncio
import logging
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import settings
from app.llm import get_chat_model
from app.prompts.expansion import QUERY_EXPANSION_SYSTEM_PROMPT
from app.prompts.rag import QUERY_REWRITE_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# 改 Prompt 时手动 +1：评估缓存用它判断 plan 是否过期。
QUERY_PLAN_VERSION = 1

MAX_KEYWORDS = 8


@dataclass(frozen=True)
class QueryPlan:
    """改写结果。`canonical` 为空表示"没有可用的改写"，调用方按原话检索。"""

    canonical: str
    keywords: list[str]


class QueryPlanDraft(BaseModel):
    """送给 `with_structured_output` 的 schema。

    它同时也是 Prompt 的一部分：字段描述会进入 JSON schema 发给模型。
    `with_structured_output` 不接受裸 dataclass，所以这里必须是 BaseModel。
    """

    canonical: str = Field(
        description="改写后的标准售后问题；无法改写时原样返回用户原话"
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="检索用关键词与同义词，最多 8 个；不要整句，不要编造实体",
    )


def clean_keywords(
    values: list[str], *, max_items: int = MAX_KEYWORDS
) -> list[str]:
    """去空、去重（保序）、截断。模型偶尔会重复或塞空白字符串。

    ch06 的指代消解也复用它，所以从私有函数提成公开接口；`max_items`
    由调用方决定（当前两处都是 8）。
    """
    seen: set[str] = set()
    result: list[str] = []
    for value in values or []:
        word = str(value).strip()
        if not word or word in seen:
            continue
        seen.add(word)
        result.append(word)
        if len(result) >= max_items:
            break
    return result


async def build_query_plan(
    question: str,
    *,
    model=None,
    timeout: float | None = None,
) -> QueryPlan:
    """把问题改写成 `QueryPlan`；任何失败都退回原话。

    `model` 与 `timeout` 是测试与评估注入用的，生产走 `get_chat_model()`
    与 `settings.rag_rewrite_timeout_seconds`。
    """
    question = question.strip()
    if not question:
        return QueryPlan("", [])

    model = model or get_chat_model()
    wait = timeout if timeout is not None else settings.rag_rewrite_timeout_seconds

    try:
        structured = model.with_structured_output(
            QueryPlanDraft, method="function_calling"
        )
        draft = await asyncio.wait_for(
            structured.ainvoke(
                [
                    SystemMessage(content=QUERY_REWRITE_SYSTEM_PROMPT),
                    HumanMessage(content=question),
                ]
            ),
            timeout=wait,
        )
        canonical = (draft.canonical or "").strip()
    except Exception as exc:
        logger.warning("查询改写失败，退回原话：%s", exc)
        return QueryPlan(question, [])

    if not canonical:
        logger.warning("查询改写返回空 canonical，退回原话")
        return QueryPlan(question, [])

    return QueryPlan(canonical, clean_keywords(getattr(draft, "keywords", [])))


class QueryExpansionDraft(BaseModel):
    """扩写的结构化输出；**只有 queries 一个字段**。"""

    queries: list[str] = Field(
        default_factory=list,
        description="3–5 条侧重点不同的检索查询；不要整段复制用户原话",
    )


_ORDER_FIELDS = (
    "order_id",
    "product",
    "category",
    "status",
    "created_at",
    "signed_at",
    "amount",
)


def _format_order(order: dict) -> str:
    """订单摘要；只给检索需要的字段，绝不把 user_id 之类带进 Prompt。"""
    lines = []
    for key in _ORDER_FIELDS:
        value = order.get(key)
        if value is not None:
            lines.append(f"- {key}: {value}")
    return "\n".join(lines)


async def build_expanded_queries(
    question: str,
    order: dict | None = None,
    *,
    model=None,
    timeout: float | None = None,
    max_queries: int | None = None,
) -> list[str]:
    """把一句退款/售后问题扩成多条检索查询；任何失败都退回原句。

    返回列表保证原问题在第一位（模型没给就补），去空、去重保序，并截断到
    `max_queries`。调用方（`retrieve_policy`）只用它做检索，不写索引。
    """
    question = question.strip()
    if not question:
        return []

    model = model or get_chat_model()
    wait = (
        timeout
        if timeout is not None
        else settings.query_expansion_timeout_seconds
    )
    limit = (
        max_queries
        if max_queries is not None
        else settings.query_expansion_max_queries
    )

    parts = [f"用户问题：{question}"]
    if order:
        summary = _format_order(order)
        if summary:
            parts.append("订单信息：\n" + summary)
    human = "\n\n".join(parts)

    try:
        structured = model.with_structured_output(
            QueryExpansionDraft, method="function_calling"
        )
        draft = await asyncio.wait_for(
            structured.ainvoke(
                [
                    SystemMessage(content=QUERY_EXPANSION_SYSTEM_PROMPT),
                    HumanMessage(content=human),
                ]
            ),
            timeout=wait,
        )
    except Exception as exc:  # noqa: BLE001 - 扩写失败退回原句
        logger.warning("Query 扩写失败，退回原句：%s", exc)
        return [question]

    cleaned: list[str] = []
    for value in getattr(draft, "queries", []) or []:
        text = str(value).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    if question not in cleaned:
        cleaned.insert(0, question)
    return cleaned[: max(1, limit)]
