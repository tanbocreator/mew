"""会话历史存储与上下文裁剪。

本模块**不 import `app.llm`**——它只跟消息和 token 打交道，可以脱离模型
单独测试。配置由调用方注入（`get_session_store` 是唯一读 `settings` 的地方），
`SessionStore` 自身不认识 settings，这样单测能给它任意参数和假时钟。

两件事各有一个必须守住的点：

- **存储侧**：内存只增不减的 dict 是这类服务最典型的慢性病，所以有两道
  上限（单会话轮数 + 会话总数）加一道 TTL，见 `SessionStore`。
- **裁剪侧**：预算与轮次下限冲突时**下限优先**——宁可超预算也不让模型
  丢掉最近的对话；实在连下限都放不下才报错，见 `build_context`。
"""

import threading
import time
from collections.abc import Callable

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately

from app.config import settings


class ContextOverflowError(Exception):
    """连最少保留轮次都塞不进预算。

    这不是"裁剪一下就能继续"的情况，而是这条输入根本不该发出去——
    调用方应把它当输入过长拒绝，而不是截断后静默降级（那样模型会拿到
    一个缺头少尾的对话，回答质量塌方还查不出原因）。
    """


class SessionStore:
    """进程内的会话历史。

    三道防线，缺一不可：
    - `max_turns`：单个会话聊太久，历史无限增长；
    - `max_sessions`：调用方不停传新的 session_id，会话数无限增长；
    - `ttl_seconds`：会话建了就再也不回来，占着内存不说还挤占 LRU 名额。

    淘汰是**惰性**的，在 `append` 里顺带做，不开后台清理线程——后台线程
    要处理生命周期和优雅退出，而这里省下的内存用惰性清理已经拿满了。
    时间全部走注入的 `clock`，TTL 才能被确定性单测（推进假时钟，不 sleep）。
    """

    def __init__(
        self,
        max_turns: int,
        max_sessions: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._ttl = ttl_seconds
        self._clock = clock
        self._sessions: dict[str, list[BaseMessage]] = {}
        self._last_seen: dict[str, float] = {}
        # append 是「追加两条 + 可能裁剪 + 可能淘汰」的组合操作，不持锁会
        # 被并发线程交错，出现只有 user 没有 assistant 的半个轮次。
        self._lock = threading.Lock()

    def append(self, session_id: str, user_text: str, assistant_text: str) -> None:
        """把一轮问答写进会话历史。

        空回复由调用方决定不写（见 spec §5.1），这里不做判断——
        「什么样的回复值得留下」是业务规则，不是存储规则。
        """
        with self._lock:
            now = self._clock()
            messages = self._sessions.setdefault(session_id, [])
            messages += [HumanMessage(user_text), AIMessage(assistant_text)]

            cap = self._max_turns * 2
            if len(messages) > cap:
                # 整对丢弃，只从头部切——半条 HumanMessage 会让上游直接 400。
                del messages[: len(messages) - cap]

            self._last_seen[session_id] = now
            self._evict(now)

    def history(self, session_id: str) -> list[BaseMessage]:
        """取会话历史副本。未知 session_id 返回空表，不建条目。

        返回副本：调用方拿到的是自己的列表，改了不会污染存储。

        这里**不触发淘汰**。读操作顺手删掉别人的会话，会让"读"产生调用方
        完全想不到的副作用；淘汰只发生在写入路径上。
        """
        with self._lock:
            messages = self._sessions.get(session_id)
            if messages is None:
                return []
            # 读也算"活动"，否则 LRU 退化成 FIFO——"最久未活动"变成"最早创建"，
            # 一个刚聊过的会话会因为创建得早而被淘汰。
            self._last_seen[session_id] = self._clock()
            return list(messages)

    def _evict(self, now: float) -> None:
        """清到不超过 max_sessions。只在 append 之后调用。

        **顺序固定：先清 TTL 过期的，再按 LRU 淘汰。** 反过来（先 LRU 到
        刚好不超限就停）会让已经过期的会话留在表里，继续占名额、继续被
        `_last_seen` 统计，直到下次写入才清。
        """
        expired = [sid for sid, seen in self._last_seen.items() if now - seen > self._ttl]
        for sid in expired:
            self._drop(sid)

        while len(self._sessions) > self._max_sessions:
            # 本轮刚写入的会话 last_seen 就是 now，永远是最新的那个，
            # 所以"淘汰最久未活动"天然不会删掉调用方正在写的会话。
            oldest = min(self._last_seen, key=lambda sid: self._last_seen[sid])
            self._drop(oldest)

    def _drop(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._last_seen.pop(session_id, None)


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

    注意"轮数"一律指**完整轮数** `min(HumanMessage 数, AIMessage 数)`：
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
    """完整轮数：问与答都齐了才算一轮。"""
    humans = sum(1 for m in messages if isinstance(m, HumanMessage))
    replies = sum(1 for m in messages if isinstance(m, AIMessage))
    return min(humans, replies)


def _last_complete_turns(history: list[BaseMessage], turns: int) -> list[BaseMessage]:
    """取 history 末尾的 `turns` 个完整轮次（不足就全给）。

    从尾部按 (human, ai) 成对回退，遇到不成对的就停——保证结果仍是 history
    的后缀，且一定以 human 开头，不会给上游送出孤立的 assistant。
    """
    pairs: list[tuple[BaseMessage, BaseMessage]] = []
    end = len(history)
    while end >= 2 and len(pairs) < turns:
        ask, reply = history[end - 2], history[end - 1]
        if isinstance(ask, HumanMessage) and isinstance(reply, AIMessage):
            pairs.append((ask, reply))
            end -= 2
        else:
            break

    out: list[BaseMessage] = []
    for ask, reply in reversed(pairs):
        out += [ask, reply]
    return out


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
                    max_turns=settings.session_max_turns,
                    max_sessions=settings.max_sessions,
                    ttl_seconds=settings.session_ttl_seconds,
                )
    return _store
