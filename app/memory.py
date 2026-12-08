"""会话映射、消息还原与上下文裁剪。

本模块**不 import `app.llm`**——它只跟消息和 token 打交道，可以脱离模型
单独测试。配置由调用方注入（`get_session_store` 是唯一读 `settings` 的地方），
`SessionStore` 自身不认识 settings，这样单测能给它任意参数和假时钟。

三件事各有一个必须守住的点：

- **映射侧**：内存只增不减的 dict 是这类服务最典型的慢性病，所以有两道
  上限（会话总数 + TTL）加 LRU，见 `SessionStore`。
- **还原侧**：库里存的是原样 OpenAI 线格式，`args` 得从 JSON 字符串解回来，
  见 `rows_to_langchain`。
- **裁剪侧**：预算与轮次下限冲突时**下限优先**——宁可超预算也不让模型
  丢掉最近的对话；实在连下限都放不下才报错，见 `build_context`。
"""

import json
import threading
import time
from collections.abc import Callable, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately

from app.config import settings
from app.repositories.messages import MessageRow


class ContextOverflowError(Exception):
    """连最少保留轮次都塞不进预算。

    这不是"裁剪一下就能继续"的情况，而是这条输入根本不该发出去——
    调用方应把它当输入过长拒绝，而不是截断后静默降级（那样模型会拿到
    一个缺头少尾的对话，回答质量塌方还查不出原因）。
    """


class SessionStore:
    """进程内的会话映射：`session_id → conversation_id`（spec §4.3）。

    库里 `conversations` 没有 `session_id` 列（教程 DDL 如此），所以这层映射
    只能待在内存里。**进程重启映射就没了**，同一个 `session_id` 会开出一条新的
    `conversations`——这是刻意接受的：落库是为了留档与倒查，不是为了让会话
    跨重启续上。

    ch01 这里存的是消息列表，ch02 起只存一个 id：历史的真相在 `messages` 表里，
    内存里再留一份就是两个迟早会漂移的副本。三道防线因此减到两道——原来的
    `max_turns`（单会话聊太久）现在归 `HISTORY_READ_LIMIT` 在 SQL 侧管，
    剩下这两道挡的是另一个攻击面：

    - `max_sessions`：调用方不停传新的 session_id，映射无限增长；
    - `ttl_seconds`：会话建了就再也不回来，占着内存不说还挤占 LRU 名额。

    淘汰是**惰性**的，在 `set` 里顺带做，不开后台清理线程——后台线程
    要处理生命周期和优雅退出，而这里省下的内存用惰性清理已经拿满了。
    时间全部走注入的 `clock`，TTL 才能被确定性单测（推进假时钟，不 sleep）。
    """

    def __init__(
        self,
        max_sessions: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_sessions = max_sessions
        self._ttl = ttl_seconds
        self._clock = clock
        self._map: dict[str, int] = {}
        self._last_seen: dict[str, float] = {}
        # ch01 的锁挡的是「追加两条 + 裁剪」被并发线程拆成半个轮次；那个组合操作
        # 没了，但 `set` 仍是一个组合操作（写映射 + 淘汰），而 `_evict` 会边遍历
        # `_last_seen` 边删条目——并发下那就是 "dictionary changed size during
        # iteration"。单事件循环里这些函数全程同步、不会被打断，锁是为"从别的
        # 线程调它"留的，两行换掉一整类难查的偶发崩溃。
        self._lock = threading.Lock()

    def get(self, session_id: str) -> int | None:
        """取会话 id。未知 session 返回 `None`，不建条目。

        这里**不触发淘汰**。读操作顺手删掉别人的会话，会让"读"产生调用方
        完全想不到的副作用；淘汰只发生在写入路径上。于是过期的映射在下一次
        `set` 之前照常解析——用户歇了两小时回来接的还是同一个会话，而不是
        被无声地换成一个新的。
        """
        with self._lock:
            conversation_id = self._map.get(session_id)
            if conversation_id is None:
                return None
            # 读也算"活动"，否则 LRU 退化成 FIFO——"最久未活动"变成"最早创建"，
            # 一个刚聊过的会话会因为创建得早而被淘汰。
            self._last_seen[session_id] = self._clock()
            return conversation_id

    def set(self, session_id: str, conversation_id: int) -> None:
        """记下映射并顺带淘汰。首轮请求在建完 `conversations` 后调用。"""
        with self._lock:
            now = self._clock()
            self._map[session_id] = conversation_id
            self._last_seen[session_id] = now
            self._evict(now)

    def _evict(self, now: float) -> None:
        """清到不超过 max_sessions。只在 set 之后调用。

        **顺序固定：先清 TTL 过期的，再按 LRU 淘汰。** 反过来（先 LRU 到
        刚好不超限就停）会让已经过期的会话留在表里，继续占名额、继续被
        `_last_seen` 统计，直到下次写入才清。
        """
        expired = [sid for sid, seen in self._last_seen.items() if now - seen > self._ttl]
        for sid in expired:
            self._drop(sid)

        while len(self._map) > self._max_sessions:
            # 本轮刚写入的会话 last_seen 就是 now，永远是最新的那个，
            # 所以"淘汰最久未活动"天然不会删掉调用方正在写的会话。
            oldest = min(self._last_seen, key=lambda sid: self._last_seen[sid])
            self._drop(oldest)

    def _drop(self, session_id: str) -> None:
        self._map.pop(session_id, None)
        self._last_seen.pop(session_id, None)


def rows_to_langchain(rows: Sequence[MessageRow]) -> list[BaseMessage]:
    """把 `messages` 表读回的行还原成 LangChain 消息（spec §7.5）。

    `tool_calls` 列里存的是**原样 OpenAI 线格式**——`function.arguments` 是
    JSON 字符串。而 `AIMessage.tool_calls` 要的是 `args` 为对象，所以这里必须
    `json.loads`：漏了这一下，参数会以字符串形态原样发给上游，模型看到的是
    一整坨带转义的文本而不是一个参数表。

    未知 role 直接抛：静默跳过一行，等于让模型拿到一段缺了口的历史，
    而调用方完全看不出来。
    """
    messages: list[BaseMessage] = []
    for row in rows:
        # ch07 的层锚点是 MySQL id；随消息带过去，日志/测试都能直接看到。
        extra = {"db_id": row.id} if row.id is not None else {}
        if row.role == "user":
            messages.append(
                HumanMessage(row.content or "", additional_kwargs=extra)
            )
        elif row.role == "assistant":
            messages.append(
                AIMessage(
                    row.content or "",
                    tool_calls=[
                        {
                            "name": call["function"]["name"],
                            "args": json.loads(call["function"]["arguments"]),
                            "id": call["id"],
                            "type": "tool_call",
                        }
                        for call in row.tool_calls or []
                    ],
                    additional_kwargs=extra,
                )
            )
        elif row.role == "tool":
            messages.append(
                ToolMessage(
                    row.content or "",
                    tool_call_id=row.tool_call_id,
                    additional_kwargs=extra,
                )
            )
        else:
            raise ValueError(
                f"未知的消息 role：{row.role!r}（会话 {row.conversation_id}）"
            )
    return messages


def build_context(
    history: list[BaseMessage],
    new_user_text: str,
    *,
    system_prompt: str,
    budget: int,
    min_keep_turns: int,
) -> list[BaseMessage]:
    """拼出这一轮要发给上游的完整消息列表。

    规则（spec §6.2）：
    1. System 恒在首位，其 token 也从预算里扣（trim_messages 的行为）；
    2. 历史按 token 预算从尾部裁剪，且不从 assistant 开头；
    3. 本轮用户消息**必须送达**——它是这次请求本身，不参与"要不要留"的权衡；
    4. 轮次下限优先于 token 上限：宁可超预算也保底 `min_keep_turns` 轮；
    5. 连下限都放不下（完整轮数 < `min_keep_turns` 却已超预算）→ 抛
       `ContextOverflowError`，不静默截断。

    注意"轮数"一律指**完整轮数**：问、答都齐了才算，带 tool_calls 的
    AIMessage 不是回答（ch02 起工具轮是 `H → A(tool_calls) → Tool → A`）。
    只有 user 没有 assistant 的半轮不算，否则规则 5 的触发条件会有歧义。
    """
    system = SystemMessage(system_prompt)
    new_user = HumanMessage(new_user_text)

    trimmed = trim_messages(
        [system, *history],
        max_tokens=budget,
        token_counter="approximate",
        strategy="last",
        start_on="human",
        include_system=True,
        allow_partial=False,
    )
    # trim_messages 保证首位是传进去的那个 SystemMessage，切掉它剩下的才是历史。
    kept = trimmed[1:]

    floor = _last_complete_turns(history, min_keep_turns)
    if len(kept) < len(floor):
        # trim 的结果历史是 history 的后缀，floor 也是，所以更长的一方包含较短的一方，
        # 直接替换不会引入重复或乱序。
        kept = floor

    result = [system, *kept, new_user]
    used = count_tokens_approximately(result)
    if used > budget and _complete_turns(result) < min_keep_turns:
        raise ContextOverflowError(
            f"输入过长：预算 {budget} tokens，实际约 {used} tokens，"
            f"且连最少 {min_keep_turns} 轮历史都放不下。请缩短这条消息后重试。"
        )
    return result


def _complete_turns(messages: list[BaseMessage]) -> int:
    """完整轮数：问与答都齐了才算一轮。

    只数**不带 tool_calls 的 AIMessage**：`AIMessage(tool_calls=...)` 是工具轮
    的中途产物，不是"回答"。把它算进去，一个断在工具执行后的半轮会顶一个
    完整轮次，规则 5（连下限都放不下就报错）于是漏判。
    """
    humans = sum(1 for m in messages if isinstance(m, HumanMessage))
    replies = sum(
        1 for m in messages if isinstance(m, AIMessage) and not m.tool_calls
    )
    return min(humans, replies)


def _last_complete_turns(history: list[BaseMessage], turns: int) -> list[BaseMessage]:
    """取 history 末尾的 `turns` 个完整轮次（不足就全给）。

    一轮从 ch02 起有两种形状：

    - `H → A`；
    - `H → A(tool_calls) → Tool* → A`（单轮工具链）。

    从尾部按轮回退，遇到不完整的轮次就停——结果仍是 history 的后缀，且一定
    以 human 开头。**半轮不能进 floor**：只带 tool_call 不带 tool 消息（断连）
    是协议违规，只有 user 没有回答则根本不算一轮。
    """
    start = len(history)
    groups: list[list[BaseMessage]] = []
    while start > 0 and len(groups) < turns:
        begin = _turn_start(history, start)
        segment = history[begin:start]
        if not _is_complete_turn(segment):
            break
        groups.append(segment)
        start = begin

    return [m for segment in reversed(groups) for m in segment]


def _turn_start(history: list[BaseMessage], end: int) -> int:
    """`history[:end]` 里最后一条 HumanMessage 的下标；一条都没有就返回 0。"""
    for index in range(end - 1, -1, -1):
        if isinstance(history[index], HumanMessage):
            return index
    return 0


def _is_complete_turn(segment: list[BaseMessage]) -> bool:
    """这一轮是否"问、答、工具回灌"全都齐了。

    工具消息必须对得上某个 tool_call 的 id：把一段带 ToolMessage 却没有
    对应 tool_call 的历史发给上游，是协议违规。
    """
    if not segment or not isinstance(segment[0], HumanMessage):
        return False

    last = segment[-1]
    if not isinstance(last, AIMessage) or last.tool_calls:
        return False

    pending: set[str] = set()
    for message in segment[1:]:
        if isinstance(message, AIMessage):
            if message is not last and not message.tool_calls:
                return False  # 中间又冒出一条回答：这不是一轮，是两轮粘在一起
            pending.update(call["id"] for call in message.tool_calls)
        elif isinstance(message, ToolMessage):
            if not pending:
                return False  # 没有待回灌的调用，孤立的 tool 消息
            pending.discard(message.tool_call_id)
        else:
            return False

    return not pending


_store: SessionStore | None = None
_store_lock = threading.Lock()


def get_session_store() -> SessionStore:
    """FastAPI 依赖用的单例。

    配置在这里注入，`SessionStore` 自己不读 settings——依赖方向是
    "外层认识配置，内层只认识参数"，这样存储层才能被任意参数单测。
    """
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = SessionStore(
                    max_sessions=settings.max_sessions,
                    ttl_seconds=settings.session_ttl_seconds,
                )
    return _store
