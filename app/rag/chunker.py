"""Markdown 结构切块：标题层级决定 category / section_path，front matter 定元数据。

本任务只做「结构」：每个末级标题下的正文先整段作为一个 `answer`。
按句子边界切分、超长递归、表格表头复写与重叠在后续任务补上。

为什么按标题切而不是定长切：知识库的召回单元必须是**一个能独立回答
问题的语义单元**。定长切会把「七天无理由」的适用条件与它的例外切到
两个块里，检索命中任意一块都答不完整。标题层级恰好是文档作者亲手
划出的语义边界，切块就顺着它走。

`category` 与 `questions` 会进入向量化文本，`section_path` 等其余
字段只是元数据——这个区分决定了「检索靠什么」与「展示靠什么」。
"""

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ATX 标题：1~6 个 # + 空白 + 标题文本，允许结尾的闭合 # 号。
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

_FENCE_PREFIXES = ("```", "~~~")

# 标题栈按层级 1..6 索引，0 位不用。
_STACK_SIZE = 7

_CATEGORY_LIMIT = 255
_SECTION_PATH_LIMIT = 512

_KEY_CLAUSE_MARKER = "【关键条款】"


@dataclass(frozen=True)
class ChunkDraft:
    """一个待落库的知识块；字段顺序与 `knowledge_chunks` 的可见列对齐。

    `frozen=True`：切块结果在构建流程里只读，任何下游想「顺手改一下」
    都必须显式重建——向量化文本一旦与落库文本分叉，检索就失去意义。
    """

    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str
    is_key_clause: bool


def vector_text(category: str, questions: str, answer: str) -> str:
    """拼出送进嵌入模型的文本：分类、问法、答案三段，各去首尾空白。

    固定用换行分隔而不是空格：三个字段语义不同，混成一行会让模型
    把「分类词」当成答案的一部分读。
    """
    return "\n".join([category.strip(), questions.strip(), answer.strip()])


def chunk_markdown(
    text: str,
    *,
    fallback_title: str = "",
    default_content_type: str = "policy",
    max_chars: int = 500,
    overlap_chars: int = 80,
) -> list[ChunkDraft]:
    """把一份 Markdown 切成语义块。

    `max_chars` / `overlap_chars` 已接入签名，本任务尚未使用：
    结构切块的下一步（按句子边界递归切分）会用到它们。
    """
    text = text.replace("﻿", "").replace("\r\n", "\n").replace("\r", "\n")
    # 文档开头的空行不影响任何语义，却会让「首行是 ---」的判断落空；
    # 统一去掉，front matter 才能被识别。
    text = text.lstrip("\n")
    front, body = _split_front_matter(text)

    doc_title = front.get("title") or fallback_title or "未命名文档"
    content_type = front.get("type") or default_content_type
    global_key_clause = bool(front.get("key_clause", False))

    chunks: list[ChunkDraft] = []
    stack: list[str | None] = [None] * _STACK_SIZE

    # None 表示「还没有遇到任何标题」的导言区（preamble）。
    current_level = 0
    current_title: str | None = None
    current_lines: list[str] = []
    in_fence = False

    def flush() -> None:
        nonlocal current_lines
        answer = "\n".join(current_lines).strip()
        current_lines = []
        if not answer:
            return

        if current_level == 0:
            questions = category = doc_title
            section_path = None
            is_key_clause = global_key_clause
        else:
            questions = current_title or doc_title
            parents = [title for title in stack[1:current_level] if title]
            category = " > ".join(parents) or doc_title
            section_path = " > ".join(
                title for title in stack[1 : current_level + 1] if title
            )
            is_key_clause = global_key_clause or any(
                _KEY_CLAUSE_MARKER in title
                for title in stack[1 : current_level + 1]
                if title
            )

        chunks.append(
            ChunkDraft(
                category=_truncate(category, _CATEGORY_LIMIT, "category"),
                questions=questions,
                answer=answer,
                section_path=(
                    _truncate(section_path, _SECTION_PATH_LIMIT, "section_path")
                    if section_path
                    else None
                ),
                content_type=content_type,
                is_key_clause=is_key_clause,
            )
        )

    for line in body.split("\n"):
        if line.lstrip().startswith(_FENCE_PREFIXES):
            # 围栏行本身保留在正文里；围栏内的 # 不是标题。
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            match = _HEADING_RE.match(line)
            if match:
                # 先收掉上一节，再更新标题栈与当前节。
                flush()
                level = len(match.group(1))
                current_level = level
                current_title = match.group(2).strip()
                stack[level] = current_title
                for deeper in range(level + 1, _STACK_SIZE):
                    stack[deeper] = None
                continue

        current_lines.append(line)

    flush()
    return chunks


def _split_front_matter(text: str) -> tuple[dict[str, object], str]:
    """拆出 YAML front matter，只认识 type / key_clause / title。

    没闭合的 `---` 不报错，整体当正文：知识文档是手写的，一条漏写的
    分隔线不该让整份文档消失，宁可把它当普通文本切进去。
    """
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text

    end = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if end is None:
        return {}, text

    front: dict[str, object] = {}
    for raw in lines[1:end]:
        if ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        key = key.strip().lower()
        value = value.strip().strip("'\"")

        if key in {"type", "title"}:
            front[key] = value
        elif key == "key_clause":
            front[key] = value.lower() in {"true", "1", "yes"}

    body = "\n".join(lines[end + 1 :])
    return front, body


def _truncate(value: str, limit: int, field: str) -> str:
    """按列宽截断并留一条 warning；截断是兜底，不是正常路径。"""
    if len(value) <= limit:
        return value
    logger.warning("%s 超过 %d 字符，已截断：%s…", field, limit, value[:30])
    return value[:limit]
