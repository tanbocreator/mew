"""AsyncSqliteSaver 的两条预检：跨实例持久化 + 双 thread 并发。

这是 spec §14 风险 1 的硬门槛：官方 sqlite checkpointer 定位是实验/本地
工作流，单连接在并发 `astream` 下是否可用必须先验掉。失败就停下来问，
不自行换 checkpointer。

这里用本地 TypedDict 建最小图，不依赖 Task 3 的 ChatState。
"""

import asyncio
from typing import TypedDict

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph


class Counter(TypedDict, total=False):
    value: int
    tag: str


def _counter_graph(checkpointer):
    def bump(state: Counter) -> dict:
        return {"value": state.get("value", 0) + 1, "tag": state.get("tag", "")}

    builder = StateGraph(Counter)
    builder.add_node("bump", bump)
    builder.add_edge(START, "bump")
    builder.add_edge("bump", END)
    return builder.compile(checkpointer=checkpointer)


def _config(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


@pytest.mark.asyncio
async def test_async_sqlite_saver_round_trip(tmp_path):
    path = tmp_path / "ckpt.sqlite"

    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        graph = _counter_graph(saver)
        await graph.ainvoke({"tag": "t1"}, _config("t1"))
        state = await graph.aget_state(_config("t1"))
        assert state.values["value"] == 1

    # 新 saver、新图实例，同一文件：状态必须还在
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        graph = _counter_graph(saver)
        state = await graph.aget_state(_config("t1"))
        assert state.values["value"] == 1
        assert state.values["tag"] == "t1"


@pytest.mark.asyncio
async def test_two_threads_do_not_cross_state(tmp_path):
    path = tmp_path / "ckpt.sqlite"

    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        graph = _counter_graph(saver)

        async def run(thread: str, tag: str, runs: int) -> None:
            config = _config(thread)
            for _ in range(runs):
                await graph.ainvoke({"tag": tag}, config)
            state = await graph.aget_state(config)
            assert state.values["tag"] == tag
            assert state.values["value"] == runs

        await asyncio.gather(
            run("a", "A", 5),
            run("b", "B", 5),
        )

        a = await graph.aget_state(_config("a"))
        b = await graph.aget_state(_config("b"))
        assert (a.values["tag"], a.values["value"]) == ("A", 5)
        assert (b.values["tag"], b.values["value"]) == ("B", 5)
