import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.memory import ContextOverflowError, SessionStore, build_context

SYSTEM = "你是客服"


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
    opts = {"max_turns": 50, "max_sessions": 1000, "ttl_seconds": 3600}
    opts.update(overrides)
    return SessionStore(clock=clock or FakeClock(), **opts)


def _turns(n: int) -> list:
    out = []
    for i in range(n):
        out += [HumanMessage(f"问题{i}"), AIMessage(f"回答{i}")]
    return out


class TestSessionStore:
    def test_history_empty_for_unknown_session(self):
        assert store().history("nope") == []

    def test_append_then_history_roundtrips(self):
        s = store()
        s.append("s1", "我要退货", "好的")
        assert [m.content for m in s.history("s1")] == ["我要退货", "好的"]

    def test_sessions_are_isolated(self):
        s = store()
        s.append("s1", "A", "a")
        s.append("s2", "B", "b")
        assert [m.content for m in s.history("s1")] == ["A", "a"]

    def test_max_turns_drops_oldest_pair(self):
        s = store(max_turns=2)
        for i in range(3):
            s.append("s1", f"u{i}", f"a{i}")
        assert [m.content for m in s.history("s1")] == ["u1", "a1", "u2", "a2"]

    def test_special_chars_in_session_id_are_opaque(self):
        """Review Focus #5：session_id 只做 dict 键，不参与路径拼接。"""
        s = store()
        weird = "订单/2024 中文 id"
        s.append(weird, "你好", "您好")
        assert [m.content for m in s.history(weird)] == ["你好", "您好"]

    def test_concurrent_appends_keep_pairs_intact(self):
        """Review Focus #1：并发 append 不能丢轮次、不能拆散 user/assistant 配对。

        一次 append 是"追加两条 + 可能裁剪"的组合操作，不是原子的。
        这条测试要求 append 内部持锁——不加锁时并发线程会交错，
        出现孤立的 user 或 assistant。
        """
        import threading

        s = store(max_turns=10000)

        def worker(w):
            for j in range(50):
                s.append("s1", f"u{w}-{j}", f"a{w}-{j}")

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        h = s.history("s1")
        assert len(h) == 4 * 50 * 2  # 一条不丢
        for i in range(0, len(h), 2):
            assert h[i].content.startswith("u")
            assert h[i + 1].content.startswith("a")
            assert h[i].content[1:] == h[i + 1].content[1:]  # 配对未被打散

    # ── 会话总数上限 / TTL / LRU（spec §6.4）──
    # 这组测试挡的是"调用方不停传新 session_id"，不是"同一会话聊太久"。

    def test_evicts_least_recently_used_when_full(self):
        clock = FakeClock()
        s = store(clock, max_sessions=2)

        s.append("s1", "A", "a")
        clock.advance(10)
        s.append("s2", "B", "b")
        clock.advance(10)
        s.history("s1")  # s1 成为最近活动
        clock.advance(10)
        s.append("s3", "C", "c")  # 满了 → 淘汰最久未活动的 s2

        assert s.history("s2") == []
        assert [m.content for m in s.history("s1")] == ["A", "a"]
        assert [m.content for m in s.history("s3")] == ["C", "c"]

    def test_expired_sessions_purged_before_lru(self):
        """先清 TTL 过期的，再动 LRU。

        若顺序反了，会淘汰一个还活跃的会话，却把一个早就过期的留着。
        """
        clock = FakeClock()
        s = store(clock, max_sessions=2, ttl_seconds=100)

        s.append("stale", "A", "a")
        clock.advance(500)  # stale 超 TTL
        s.append("s2", "B", "b")
        clock.advance(10)
        s.append("s3", "C", "c")  # 满了：应清掉 stale，而不是淘汰 s2

        assert s.history("stale") == []
        assert [m.content for m in s.history("s2")] == ["B", "b"]

    def test_eviction_never_drops_the_session_being_written(self):
        """淘汰发生在本轮写入之后。

        否则刚好被淘汰的那个会话，用户下一轮会发现自己的消息没了，
        而这一轮回复已经发出去了——用户看到的和存下来的对不上。
        """
        clock = FakeClock()
        s = store(clock, max_sessions=1, ttl_seconds=10**9)

        s.append("s1", "A", "a")
        clock.advance(10)
        s.append("s2", "B", "b")  # 只剩 1 个位置 → s1 被淘汰，s2 必须在

        assert s.history("s1") == []
        assert [m.content for m in s.history("s2")] == ["B", "b"]


class TestBuildContext:
    def test_includes_system_and_new_user_message(self):
        ctx = build_context(
            [], "你好", system_prompt=SYSTEM, budget=1000, min_keep_turns=2
        )
        assert ctx[0] == SystemMessage(SYSTEM)
        assert ctx[-1] == HumanMessage("你好")

    def test_keeps_min_turns_even_over_budget(self):
        """规则 4：轮次下限优先于 token 上限。"""
        ctx = build_context(
            _turns(10), "新问题", system_prompt=SYSTEM, budget=1, min_keep_turns=2
        )
        # 至少 System + 最近 2 轮（4 条）+ 本轮 user
        assert len(ctx) >= 1 + 4 + 1
        assert ctx[-1] == HumanMessage("新问题")

    def test_never_starts_with_orphan_assistant(self):
        ctx = build_context(
            _turns(5), "新问题", system_prompt=SYSTEM, budget=60, min_keep_turns=1
        )
        assert ctx[1].type == "human"

    def test_trims_within_budget_when_possible(self):
        ctx = build_context(
            _turns(1), "新问题", system_prompt=SYSTEM, budget=10000, min_keep_turns=1
        )
        assert [m.content for m in ctx] == ["你是客服", "问题0", "回答0", "新问题"]

    def test_raises_on_impossible_budget(self):
        """规则 5：连下限都塞不进去 → 报错，不静默截断。"""
        with pytest.raises(ContextOverflowError) as exc:
            build_context(
                [],
                "长" * 5000,
                system_prompt=SYSTEM,
                budget=10,
                min_keep_turns=2,
            )
        msg = str(exc.value)
        assert "10" in msg  # 预算
        assert "5000" in msg or str(len(msg))  # 实际估算
