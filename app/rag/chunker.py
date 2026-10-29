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

# 句界只看句末标点与换行。分号「；」刻意不算：中文长句里分号连接的
# 分句共享同一个主题，从分号切开会让每块都缺半句语义。
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?])|\n")

# 表格分隔行（| --- | --- |）；还需同时含 - 与 | 才算分隔行。
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")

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
        body_text = "\n".join(current_lines).strip()
        current_lines = []
        if not body_text:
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

        truncated_category = _truncate(category, _CATEGORY_LIMIT, "category")
        truncated_path = (
            _truncate(section_path, _SECTION_PATH_LIMIT, "section_path")
            if section_path
            else None
        )

        # 同一个 section 的正文可能切成多块：元数据相同，answer 不同。
        for piece in _split_body(body_text, max_chars, overlap_chars):
            chunks.append(
                ChunkDraft(
                    category=truncated_category,
                    questions=questions,
                    answer=piece,
                    section_path=truncated_path,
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


def _split_body(body: str, max_chars: int, overlap_chars: int) -> list[str]:
    """把一个 section 的正文切成若干块。

    三种块各有自己的切法：
    - 文本：按句子边界累积，块间带「完整句子」的重叠；
    - 表格：按行切，表头与分隔行在每个块里复写；
    - 代码：整块不可拆（拆开的代码没有意义），但允许与紧邻的
      一段短文合并进同一块——代码示例与它的说明本就是一个语义单元。
    """
    pieces: list[str] = []
    last_text: str | None = None
    last_kind: str | None = None

    for kind, content in _blocks(body):
        if kind == "table":
            pieces.extend(_split_table(content, max_chars))
            last_text = None
            last_kind = "table"
            continue

        if kind == "code":
            if (
                last_kind == "text"
                and pieces
                and len(pieces[-1]) + 1 + len(content) <= max_chars
            ):
                pieces[-1] = pieces[-1] + "\n" + content
            else:
                pieces.append(content)
            last_text = None
            last_kind = "code"
            continue

        text_pieces = _split_paragraph(content, max_chars, overlap_chars)
        for position, piece in enumerate(text_pieces):
            candidate = piece
            if last_text is not None:
                prefix = _overlap_prefix(last_text, overlap_chars)
                if prefix and len(prefix) + len(piece) <= max_chars:
                    candidate = prefix + piece

            if (
                position == 0
                and last_kind == "code"
                and pieces
                and len(pieces[-1]) + 1 + len(candidate) <= max_chars
            ):
                pieces[-1] = pieces[-1] + "\n" + candidate
            else:
                pieces.append(candidate)

            last_text = piece
        last_kind = "text"

    return pieces


def _blocks(body: str) -> list[tuple[str, str]]:
    """把正文拆成按原顺序排列的 `("text" | "code" | "table", 内容)`。

    代码块从围栏行收到下一个同种围栏行；未闭合的围栏吃到正文末尾
    （宁可当代码，也不把半截代码当普通文本按句切开）。
    表格用「当前行含 | 且下一行是合法分隔行」识别。
    """
    lines = body.split("\n")
    blocks: list[tuple[str, str]] = []
    text_lines: list[str] = []

    def flush_text() -> None:
        nonlocal text_lines
        content = "\n".join(text_lines).strip()
        if content:
            blocks.append(("text", content))
        text_lines = []

    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.lstrip()

        if stripped.startswith(_FENCE_PREFIXES):
            flush_text()
            fence = stripped[:3]
            code = [line]
            index += 1
            while index < len(lines):
                code.append(lines[index])
                if lines[index].lstrip().startswith(fence):
                    index += 1
                    break
                index += 1
            blocks.append(("code", "\n".join(code)))
            continue

        if _is_table_start(lines, index):
            flush_text()
            table = [line, lines[index + 1]]
            index += 2
            while (
                index < len(lines)
                and lines[index].strip()
                and "|" in lines[index]
            ):
                table.append(lines[index])
                index += 1
            blocks.append(("table", "\n".join(table)))
            continue

        if not line.strip():
            flush_text()
            index += 1
            continue

        text_lines.append(line)
        index += 1

    flush_text()
    return blocks


def _is_table_start(lines: list[str], index: int) -> bool:
    if "|" not in lines[index] or index + 1 >= len(lines):
        return False
    separator = lines[index + 1]
    return (
        "|" in separator
        and "-" in separator
        and _TABLE_SEP_RE.match(separator) is not None
    )


def _split_paragraph(
    text: str, max_chars: int, overlap_chars: int
) -> list[str]:
    """按句子边界累积成块；单句超长时按 `max_chars` 硬切兜底。

    累积上限取 `max_chars - overlap_chars`：给下一块开头的重叠句
    预留位置，否则带重叠的块会稳定超出上限。
    """
    # 整段本来就装得下：原样返回，不重排句子与换行。切块的目的是
    # 让每块可独立阅读，而不是把所有文本都重写过一遍。
    if len(text) <= max_chars:
        return [text]

    target = max(1, max_chars - overlap_chars)
    pieces: list[str] = []
    current = ""

    def push() -> None:
        nonlocal current
        if current:
            pieces.append(current)
            current = ""

    for sentence in _sentences(text):
        if len(sentence) > max_chars:
            logger.warning(
                "单句超过 %d 字符，按上限硬切：%s…", max_chars, sentence[:30]
            )
            push()
            for start in range(0, len(sentence), max_chars):
                pieces.append(sentence[start : start + max_chars])
            continue

        if current and len(current) + len(sentence) > target:
            push()
        current += sentence

    push()
    return pieces


def _split_table(content: str, max_chars: int) -> list[str]:
    """按数据行切表：表头与分隔行在每个块里复写，单行永不拆开。

    一行本身超过上限也整行保留——拆开的表格行既读不懂，
    也无法再拼回原来的列语义。
    """
    lines = content.split("\n")
    if len(lines) < 3:
        return [content]

    header = "\n".join(lines[:2])
    chunks: list[str] = []
    current = header
    has_row = False

    for row in lines[2:]:
        candidate = current + "\n" + row
        if has_row and len(candidate) > max_chars:
            chunks.append(current)
            current = header + "\n" + row
        else:
            current = candidate
        has_row = True

    chunks.append(current)
    return chunks


def _overlap_prefix(prev_text: str, overlap_chars: int) -> str:
    """从上一块尾部取**完整句子**做重叠；最后一句本身超限则不重叠。"""
    if overlap_chars <= 0:
        return ""

    sentences = _sentences(prev_text)
    if not sentences or len(sentences[-1]) > overlap_chars:
        return ""

    picked: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        if total + len(sentence) > overlap_chars:
            break
        picked.append(sentence)
        total += len(sentence)
    return "".join(reversed(picked))


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]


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
