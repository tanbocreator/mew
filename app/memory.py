"""会话映射与消息还原。

本模块**不 import `app.llm`**——它只跟消息打交道，可以脱离模型单独测试。
配置由调用方注入（`get_session_store` 是唯一读 `settings` 的地方），
`SessionStore` 自身不认识 settings，这样单测能给它任意参数和假时钟。

两件事各有一个必须守住的点：

- **映射侧**：内存只增不减的 dict 是这类服务最典型的慢性病，所以有两道
  上限（会话总数 + TTL）加 LRU，见 `SessionStore`。
- **还原侧**：库里存的是原样 OpenAI 线格式，`args` 得从 JSON 字符串解回来，
  见 `rows_to_langchain`。

ch07 起「调模型前怎么裁历史」搬到了 `app/context/`（三层 + 摘要 + 预算），
本模块只负责会话映射与行还原，不再定义 `build_context`。
"""

import json
import threading
import time
from collections.abc import Callable, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)

from app.config import settings
from app.repositories.messages import MessageRow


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
