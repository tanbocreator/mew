"""工具执行外壳：什么该重试、什么不该、失败了回灌什么（spec §6.2-6.4）。

这里的每个用例都在钉一条"不做会静默错"的行为：
不重试校验失败、重试执行失败、超时算失败、取消不算失败。
"""

import asyncio

import pytest
from langchain_core.tools import tool

from app.tools.runner import ToolNotFound, ToolRefusal, run_tool


def _call(name: str, args: dict, call_id: str = "call_1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@tool
def ok_tool(order_id: str) -> dict:
    """永远成功。"""
    return {"order_id": order_id, "status": "已发货"}


def _counting_tool(failures: int, counter: list[int], exc: Exception):
    """造一个"前 failures 次抛 exc、之后成功"的工具，并记录被调用了几次。

    `@tool` 要求签名带类型标注，所以计数器走闭包而不是形参——形参会被
    写进 JSON Schema 送给模型（spec §5.3）。
    """

    @tool
    def flaky(order_id: str) -> dict:
        """会抖的工具。"""
        counter.append(1)
        if len(counter) <= failures:
            raise exc
        return {"order_id": order_id, "status": "已发货"}

    return flaky


@pytest.mark.asyncio
async def test_runner_returns_tool_call_id_and_name() -> None:
    """tool_call_id 是回灌时的连接键，错一个字符模型就对不上号。

    编排层要拿它拼 ToolMessage，模型要拿它把结果对回自己发起的那个调用。
    """
    outcome = await run_tool(ok_tool, _call("ok_tool", {"order_id": "A1"}, "call_abc"))
    assert outcome.tool_call_id == "call_abc"
    assert outcome.name == "ok_tool"
    assert outcome.ok is True
    assert outcome.not_found is False  # 正常结果不许被误标成"没找到"
    assert "已发货" in outcome.content


@pytest.mark.asyncio
@pytest.mark.parametrize("call_id", [None, "missing"])
async def test_runner_supplies_a_missing_tool_call_id(call_id) -> None:
    """上游省略 id 时不能让整轮炸在 AttributeError / KeyError 上。

    LangChain 的实际行为（实测）：`id` 缺失 → 工具内部 `KeyError: 'id'`；
    `id=None` → 返回**裸 dict** 而不是 `ToolMessage`，`message.content`
    一取就 AttributeError，最后用户看到 `tool_start` 后跟一个内部错误。
    补一个 id 是最小修法：工具正常执行，回灌的连接键与落库的也对得上。
    """
    call = _call("ok_tool", {"order_id": "A1"})
    if call_id is None:
        call["id"] = None
    else:
        call.pop("id")

    outcome = await run_tool(ok_tool, call)

    assert outcome.ok is True
    assert outcome.tool_call_id  # 补上了，非空
    assert outcome.tool_call_id.startswith("call_")
    assert "已发货" in outcome.content


class _Spy:
    """数 `run_tool` 到底叫了工具几次。

    为什么要这一层：校验失败时工具**函数体一次都不会进**（pydantic 在
    进函数之前就拦了），所以工具内部那个 `counter` 不管重试与否都是空的，
    它证明不了"没重试"。真正能证明的只有"`ainvoke` 被叫了几次"。

    只转发 `run_tool` 真正会用到的那两个属性，里面的 `inner` 是真的
    langchain 工具——校验错误是真的，控制流也是真的。
    """

    name = "spy"
    description = "spy"

    def __init__(self, inner, calls: list) -> None:
        self._inner = inner
        self._calls = calls
        # ch08：run_tool → engine 需要 ToolSpec 的三要素；从被代理的真工具取。
        self.args_schema = inner.args_schema

    async def ainvoke(self, tool_call: dict):
        self._calls.append(tool_call)
        return await self._inner.ainvoke(tool_call)


@pytest.mark.asyncio
async def test_runner_does_not_retry_when_there_is_no_result(monkeypatch) -> None:
    """查不到是**确定的结果**，不是抖动：不重试，也不渲染成故障。

    `max_retries` 开到 3——不开的话"重试一次"的实现也能让次数对上。
    这条同时钉住 `ok=True` + `not_found=True` 这个组合：工具没坏，
    只是没有结果。编排层据此决定这一对轨迹不落库（2026-10-19 的规矩）。
    """
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 3)
    counter: list[int] = []
    tool = _counting_tool(
        failures=99, counter=counter, exc=ToolNotFound("常见问题库里没有找到")
    )

    outcome = await run_tool(tool, _call("flaky", {"order_id": "A1"}))

    assert counter == [1]  # 只调了一次
    assert outcome.ok is True  # 工具没坏
    assert outcome.not_found is True  # 但也没有结果
    assert outcome.content == "常见问题库里没有找到"  # 原话回灌，不包装成故障


@pytest.mark.asyncio
async def test_runner_does_not_retry_on_validation_error(monkeypatch) -> None:
    """参数错了重试一百次还是错，直接回灌让模型改参数（spec §6.2）。

    `max_retries` 故意开到 3——不开的话"只重试一次"的实现也能让次数对得上，
    这条测试就抓不住那个 bug 了。
    """
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 3)
    counter: list[int] = []
    calls: list[dict] = []
    tool = _counting_tool(failures=0, counter=counter, exc=RuntimeError("不该发生"))

    outcome = await run_tool(_Spy(tool, calls), _call("flaky", {}))

    # ch08：引擎在 ainvoke 之前用 JSON Schema 校验，工具一次都不会被调用；
    # 旧实现是进了 ainvoke 才由 pydantic 拦下。两种都证明「不许重试」。
    assert len(calls) == 0  # 前置校验拦下，一次都不调
    assert outcome.ok is False
    assert counter == []  # 函数体一次都没进去
    assert "order_id" in outcome.content  # 得说清是哪个参数错了


@pytest.mark.asyncio
async def test_runner_retries_until_max_then_reports_failure(monkeypatch) -> None:
    """执行期出错要重试，重试次数用完才认输（spec §6.3）。

    mock 工具不会抖，这条是给将来接真实系统 API 留的位置——真实接口才是
    会抖的那个，而"抖一下就告诉用户查不到"是白丢的准确率。
    """
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 2)
    counter: list[int] = []
    tool = _counting_tool(failures=99, counter=counter, exc=ConnectionError("接口抖了"))

    outcome = await run_tool(tool, _call("flaky", {"order_id": "A1"}))

    assert len(counter) == 3  # 首次 + 2 次重试
    assert outcome.ok is False
    assert "ConnectionError" in outcome.content


@pytest.mark.asyncio
async def test_runner_recovers_within_the_retry_budget(monkeypatch) -> None:
    """第一次失败、第二次成功，结果必须是成功。

    只测"重试到用完还是失败"的话，一个"重试但不采用结果"的实现也是绿的。
    """
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 1)
    counter: list[int] = []
    tool = _counting_tool(failures=1, counter=counter, exc=ConnectionError("抖了一下"))

    outcome = await run_tool(tool, _call("flaky", {"order_id": "A1"}))

    assert outcome.ok is True
    assert len(counter) == 2


@pytest.mark.asyncio
async def test_runner_treats_timeout_as_failure(monkeypatch) -> None:
    """超时算失败，且回灌的内容要说明是超时而不是别的原因。

    mock 工具不会超时，所以这里现造一个慢工具——没有这条，`wait_for` 那行
    写错了也看不出来，而那正是真实 API 最常见的失败形态。
    """
    monkeypatch.setattr("app.tools.engine.settings.tool_timeout_seconds", 0.05)
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 0)
    counter: list[int] = []

    @tool
    async def slow(order_id: str) -> dict:
        """慢得要死。"""
        counter.append(1)
        await asyncio.sleep(5)
        return {"order_id": order_id}

    outcome = await run_tool(slow, _call("slow", {"order_id": "A1"}))

    assert outcome.ok is False
    assert "超时" in outcome.content
    assert len(counter) == 1  # max_retries=0，一次就是一次
    assert outcome.elapsed_ms < 2000  # 没真等到 5 秒，是被 wait_for 掐掉的


@pytest.mark.asyncio
async def test_runner_reports_elapsed_ms() -> None:
    """耗时是给 SSE 状态帧用的（spec §7.2），必须真的测了而不是填 0。"""
    outcome = await run_tool(ok_tool, _call("ok_tool", {"order_id": "A1"}))
    assert outcome.elapsed_ms >= 0
    assert outcome.elapsed_ms < 5000  # 一个 mock 工具不该花掉几秒


@pytest.mark.asyncio
async def test_refusal_is_not_retried(monkeypatch) -> None:
    """证据不足是确定结果：重试不会让证据变多（spec §11.1）。"""
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 3)
    counter: list[int] = []
    tool = _counting_tool(
        failures=99, counter=counter, exc=ToolRefusal("证据不足，先不猜")
    )

    outcome = await run_tool(tool, _call("flaky", {"order_id": "A1"}))

    assert counter == [1]
    assert outcome.ok is True
    assert outcome.refused is True
    assert outcome.not_found is False


@pytest.mark.asyncio
async def test_refusal_is_checked_before_generic_exception(monkeypatch) -> None:
    """ToolRefusal 继承 Exception；接的顺序错了就会被当故障重试。"""
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 3)
    counter: list[int] = []
    tool = _counting_tool(
        failures=99, counter=counter, exc=ToolRefusal("证据不足")
    )

    outcome = await run_tool(tool, _call("flaky", {"order_id": "A1"}))

    assert outcome.content == "证据不足"
    assert "执行出错" not in outcome.content
    assert counter == [1]


@pytest.mark.asyncio
async def test_timeout_override_is_used(monkeypatch) -> None:
    """query_faq 需要比普通工具更长的超时；文案要报本次的值。"""
    monkeypatch.setattr("app.tools.engine.settings.tool_timeout_seconds", 5)
    counter: list[int] = []

    @tool
    async def slow(order_id: str) -> dict:
        """慢。"""
        counter.append(1)
        await asyncio.sleep(0.1)
        return {"order_id": order_id}

    outcome = await run_tool(
        slow, _call("slow", {"order_id": "A1"}), timeout_seconds=0.01, max_retries=0
    )

    assert outcome.ok is False
    assert "0.01" in outcome.content
    assert counter == [1]


@pytest.mark.asyncio
async def test_max_retries_override(monkeypatch) -> None:
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 3)
    counter: list[int] = []
    tool = _counting_tool(
        failures=99, counter=counter, exc=ConnectionError("接口抖了")
    )

    outcome = await run_tool(
        tool, _call("flaky", {"order_id": "A1"}), max_retries=0
    )

    assert counter == [1]
    assert outcome.ok is False


@pytest.mark.asyncio
async def test_default_timeout_still_from_settings(monkeypatch) -> None:
    monkeypatch.setattr("app.tools.engine.settings.tool_timeout_seconds", 0.01)
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 0)

    @tool
    async def slow(order_id: str) -> dict:
        """慢。"""
        await asyncio.sleep(0.1)
        return {"order_id": order_id}

    outcome = await run_tool(slow, _call("slow", {"order_id": "A1"}))

    assert outcome.ok is False
    assert "0.01" in outcome.content


@pytest.mark.asyncio
async def test_runner_does_not_swallow_cancellation(monkeypatch) -> None:
    """客户端断连传进来的取消必须继续往上抛，不能变成一条"工具失败"。

    这条钉的是 `except Exception` 这个选择：`asyncio.CancelledError` 继承自
    `BaseException`，所以天然漏得过去；谁把它改成 `except BaseException`，
    断连就会伪装成工具失败被写进历史——用户重连后看到一句没发生过的
    "查询失败"，而那一轮其实是被他自己掐掉的。
    """
    monkeypatch.setattr("app.tools.engine.settings.tool_max_retries", 3)
    counter: list[int] = []
    tool = _counting_tool(
        failures=99, counter=counter, exc=asyncio.CancelledError("客户端走了")
    )

    with pytest.raises(asyncio.CancelledError):
        await run_tool(tool, _call("flaky", {"order_id": "A1"}))

    assert len(counter) == 1  # 取消不重试
