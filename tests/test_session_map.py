"""会话映射（`session_id → conversation_id`）与消息行还原（spec §4.3 / §7.5）。

ch01 的 `SessionStore` 存的是消息列表，ch02 改成只存一个 id——历史真相在
`messages` 表里，内存里再留一份就成了两个会漂移的副本。但**淘汰逻辑一套没动**：
`max_sessions` + TTL + LRU 三道防线挡的是「调用方不停传新 session_id」，
跟存的是消息还是 id 无关。

本文件不打库、不打上游：映射本身是纯内存结构，`rows_to_langchain` 是纯函数。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.memory import SessionStore, rows_to_langchain
from app.repositories.messages import MessageRow


class FakeClock:
    """可推进的假时钟。TTL / LRU 必须能确定性测试，所以时间不能来自真表。"""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def store(clock=None, **overrides) -> SessionStore:
    """默认值刻意写死在测试里，与 settings 隔离，本机 .env 改动不会串味。"""
    opts = {"max_sessions": 1000, "ttl_seconds": 3600}
    opts.update(overrides)
    return SessionStore(clock=clock or FakeClock(), **opts)


class TestSessionMap:
    def test_unknown_session_resolves_to_none(self):
        """没见过的 session 不建条目——建了就等于凭空长出一个空会话。"""
        assert store().get("nope") is None

    def test_set_then_get_roundtrips(self):
        s = store()
        s.set("s1", 42)
        assert s.get("s1") == 42

    def test_sessions_are_isolated(self):
        s = store()
        s.set("s1", 1)
        s.set("s2", 2)
        assert (s.get("s1"), s.get("s2")) == (1, 2)

    def test_set_overwrites_existing_mapping(self):
        s = store()
        s.set("s1", 1)
        s.set("s1", 2)
        assert s.get("s1") == 2

    def test_get_marks_session_as_recently_used(self):
        """读也算活动，否则 LRU 退化成 FIFO。

        「最久未活动」变成「最早创建」之后，一个刚聊过的会话会因为创建得早
        而被淘汰掉。
        """
        clock = FakeClock()
        s = store(clock, max_sessions=2)

        s.set("a", 1)
        clock.advance(10)
        s.set("b", 2)
        clock.advance(10)
        s.get("a")  # a 成为最近活动
        clock.advance(10)
        s.set("c", 3)  # 满了 → 该淘汰 b，不是 a

        assert s.get("b") is None
        assert (s.get("a"), s.get("c")) == (1, 3)

    def test_expired_session_is_purged_on_next_write(self):
        """淘汰是惰性的：只在写入路径上发生，读不产生调用方想不到的副作用。"""
        clock = FakeClock()
        s = store(clock, max_sessions=2, ttl_seconds=100)

        s.set("stale", 1)
        clock.advance(500)  # stale 超 TTL
        s.set("b", 2)
        clock.advance(10)
        s.set("c", 3)  # 满了 → 该清 stale，而不是淘汰还活跃的 b

        assert s.get("stale") is None
        assert s.get("b") == 2

    def test_expired_mapping_still_resolves_before_any_write(self):
        """过期不等于立刻消失。

        淘汰靠写入触发，所以在下一次 `set` 之前，过期的映射照常解析——
        用户歇了两小时回来接着聊，接的还是同一个会话，而不是被无声地
        换成一个新会话。这条是 ch01 带过来的行为，改法变了、口径没变。
        """
        clock = FakeClock()
        s = store(clock, ttl_seconds=100)
        s.set("a", 1)
        clock.advance(500)
        assert s.get("a") == 1

    def test_eviction_never_drops_the_session_being_written(self):
        """本轮刚写的映射不能是本轮被淘汰的那个。"""
        clock = FakeClock()
        s = store(clock, max_sessions=1, ttl_seconds=10**9)

        s.set("s1", 1)
        clock.advance(10)
        s.set("s2", 2)  # 只剩 1 个位置 → s1 被淘汰，s2 必须在

        assert s.get("s1") is None
        assert s.get("s2") == 2

    def test_special_chars_in_session_id_are_opaque(self):
        """session_id 只做 dict 键，不参与任何路径拼接或 SQL 拼串。"""
        s = store()
        weird = "订单/2024 中文 id'; DROP TABLE messages; --"
        s.set(weird, 7)
        assert s.get(weird) == 7

    def test_concurrent_set_and_get_do_not_corrupt_the_store(self):
        """并发下的组合操作不能把内部结构搞坏。

        `set` 会边遍历 `_last_seen` 边删条目，而 `get` 同时在写它——不加锁
        就是 "dictionary changed size during iteration"，一种只在生产上偶发、
        本地永远复现不了的崩溃。max_sessions 压到 8 就是为了让淘汰每次都在跑。

        这是**冒烟**不是证明：竞态本来就可能碰巧不触发。它挡的是"有人把锁
        删了"这种改动——删掉之后这条会开始零星地红。
        """
        import threading

        s = store(max_sessions=8)
        errors: list[BaseException] = []

        def worker(w: int) -> None:
            try:
                for j in range(200):
                    s.set(f"s{w}-{j % 20}", w * 1000 + j)
                    s.get(f"s{(w + 1) % 4}-{j % 20}")
            except BaseException as exc:  # noqa: BLE001 — 线程里的异常不会自己抛到主线程
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []


class TestRowsToLangchain:
    """`messages` 表的一行 → 一条 LangChain 消息。"""

    def test_maps_roles(self):
        rows = [
            MessageRow(1, "user", "你好", None, None),
            MessageRow(1, "assistant", "您好", None, None),
        ]
        msgs = rows_to_langchain(rows)
        assert [type(m) for m in msgs] == [HumanMessage, AIMessage]
        assert [m.content for m in msgs] == ["你好", "您好"]

    def test_restores_tool_calls(self):
        """库里存的是原样 OpenAI 线格式，`arguments` 是 JSON **字符串**。

        还原成 `AIMessage.tool_calls` 时必须 `json.loads` 成 dict——交给上游
        的对象里 `args` 得是对象，字符串会被当成参数内容原样发过去。
        """
        rows = [
            MessageRow(
                1,
                "assistant",
                "",
                [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "query_order",
                            "arguments": '{"order_id": "1001"}',
                        },
                    }
                ],
                None,
            )
        ]
        msgs = rows_to_langchain(rows)
        assert msgs[0].tool_calls[0]["name"] == "query_order"
        assert msgs[0].tool_calls[0]["args"] == {"order_id": "1001"}
        assert msgs[0].tool_calls[0]["id"] == "call_1"

    def test_restores_tool_result(self):
        rows = [MessageRow(1, "tool", "已发货", None, "call_1")]
        msgs = rows_to_langchain(rows)
        assert isinstance(msgs[0], ToolMessage)
        assert msgs[0].content == "已发货"
        assert msgs[0].tool_call_id == "call_1"

    def test_assistant_without_tool_calls_gets_empty_list(self):
        """`tool_calls` 列是 NULL 时给空列表，不是 `None`。

        `AIMessage.tool_calls` 的契约是 list，下游（Task 8 的编排）会直接遍历它。
        """
        msgs = rows_to_langchain([MessageRow(1, "assistant", "在的", None, None)])
        assert msgs[0].tool_calls == []

    def test_unknown_role_raises(self):
        """静默丢掉一行，等于让模型拿到一段缺了口的历史，而没人知道。"""
        with pytest.raises(ValueError, match="role"):
            rows_to_langchain([MessageRow(1, "system", "越权", None, None)])

    def test_db_id_is_kept_in_additional_kwargs(self):
        """ch07 的层锚点是 MySQL id；还原时必须随消息带过去。"""
        rows = [
            MessageRow(1, "user", "你好", None, None, id=101),
            MessageRow(1, "tool", "已发货", None, "call_1", id=102),
        ]

        msgs = rows_to_langchain(rows)

        assert msgs[0].additional_kwargs["db_id"] == 101
        assert msgs[1].additional_kwargs["db_id"] == 102
