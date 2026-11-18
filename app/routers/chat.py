"""`POST /api/chat`：SSE 流式对话 + 单轮工具链 + 落库。

三段结构，缺一不可：

- 依赖阶段（`_turn_dep`）在**响应体开始发送之前**把会话定下来、把历史读出来、
  把上下文裁好、把本轮 user 消息落库。放这里的两个理由：spec §10 要求上下文
  超预算返真 400、依赖阶段 DB 失败返真 503，而生成器一旦开始 yield，HTTP
  状态码就已经发出去了、再也改不了。
- `_stream_reply` 是生成器主体，**刻意抽成模块级函数**：TestClient 没法
  在流中途掐断，断连路径只能靠直接驱动它来测。
- `chat` 是路由，薄薄一层转发。

**user 消息在依赖阶段 `await` 写、assistant 回复在生成器收尾时投队列**——这不是
随手的分工，是 spec §4.4 那张表：依赖阶段取消管不到，可以放心 await；响应开始
之后的写入一律 `put_nowait`（ch01 实测：断连时 `finally` 里的 `await` 会被立刻
再次取消，什么都写不进去）。

ch02 加的编排是**单轮**的（spec §7）：第一轮绑上工具，模型要是调了，就执行、
落库、**摘掉工具**再问第二轮。不是 Agent 循环——只做一次工具调用，第二轮
模型压根无从再调。
"""

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import get_session
from app.llm import get_chat_model
from app.memory import (
    ContextOverflowError,
    SessionStore,
    build_context,
    get_session_store,
    rows_to_langchain,
)
from app.prompts.customer_service import (
    DEFAULT_BRAND_NAME,
    DEFAULT_BUSINESS_SCOPE,
    REFUSAL_REPLY,
    render_system_message,
)
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many, recent
from app.schemas import ChatRequest
from app.tools import ALL_TOOLS, TOOLS_BY_NAME
from app.tools.runner import (
    ToolOutcome,
    TurnArtifacts,
    current_conversation_id,
    current_turn_artifacts,
    ensure_tool_call_id,
    run_tool,
    set_current_conversation,
)
from app.write_queue import WriteQueue

logger = logging.getLogger(__name__)

router = APIRouter()


@dataclass(frozen=True)
class _Turn:
    """依赖阶段算完、生成器阶段要用的那一份东西。

    打包成一个值往下传，而不是让生成器自己再取一遍：`conversation_id` 是依赖
    阶段定下来的事实，重取一次就可能取到别的（映射刚好在这一瞬间被淘汰了）。
    """

    context: list[BaseMessage]
    conversation_id: int


def get_write_queue(request: Request) -> WriteQueue:
    """写队列的依赖。实例由 lifespan 建好挂在 `app.state` 上。

    做成依赖而不是模块级单例，是为了测试能塞一个跑在 SQLite 上的队列进来——
    生产那个队列的 session 工厂指向真库，单测碰不得。
    """
    return request.app.state.write_queue


async def _turn_dep(
    req: ChatRequest,
    session: AsyncSession = Depends(get_session),
    store: SessionStore = Depends(get_session_store),
) -> _Turn:
    """依赖阶段：定会话 → 读历史 → 裁剪 → 写 user 消息。

    `get_session` 的建立本身不碰库（连接是懒的），所以真正会失败的读写都在
    下面这个 try 里。

    **顺序是刻意的，两处都不能挪：**

    - **先读历史，再写 user 消息。** 反过来的话，刚写进去的那条 user 会被
      `recent` 读回来，而 `build_context` 又把本轮消息当"请求本身"追加在末尾
      ——同一条消息会给上游发两遍。顺带捡到一个好处：超预算返 400 时，库里
      不会留下一行根本没打到上游的孤儿 user 消息。
    - **写 user 消息用 `await`。** 这是 spec §4.4 表里的第一格：此刻响应还没
      开始，取消管不到这里；而且"请求一进来就落库"才保证断连也留得下痕迹。
    """
    system_prompt = render_system_message(
        brand_name=DEFAULT_BRAND_NAME, business_scope=DEFAULT_BUSINESS_SCOPE
    )
    try:
        conversation_id = store.get(req.session_id)
        if conversation_id is None:
            conversation_id = await create_conversation(session, user_id=req.user_id)
            store.set(req.session_id, conversation_id)

        rows = await recent(session, conversation_id, settings.history_read_limit)
        context = build_context(
            rows_to_langchain(rows),
            req.message,
            system_prompt=system_prompt.content,
            budget=settings.context_token_budget,
            min_keep_turns=settings.min_keep_turns,
        )
        await append_many(
            session, [MessageRow(conversation_id, "user", req.message, None, None)]
        )
    except ContextOverflowError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        # spec §10：**不静默降级成"当没有历史"继续聊。** 多轮上下文是已承诺的
        # 功能，假装还能聊比明确报错更糟——用户会以为客服记得，而它其实忘了。
        raise HTTPException(
            status_code=503, detail="数据库暂时不可用，请稍后重试"
        ) from exc

    return _Turn(context=context, conversation_id=conversation_id)


def _wire_tool_call(call: dict) -> dict:
    """LangChain 的 tool_call → 落库用的 OpenAI 线格式（spec §7.4）。

    `arguments` 必须是 **JSON 字符串**：这一列存原样线格式，读回来时
    `rows_to_langchain` 会 `json.loads` 它。存成对象的话，读回来 `json.loads`
    一个 dict 直接 TypeError——而报错发生在**下一轮**读历史的时候，离写入点
    隔了一整个请求。`ensure_ascii=False` 是为了中文参数不变成一串 `\\uXXXX`。
    """
    return {
        "id": call["id"],
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": json.dumps(call["args"], ensure_ascii=False),
        },
    }


def _fallback_reply(tool_ok: bool) -> str:
    """第二轮一个字都没吐时，替模型说一句话（spec §10）。

    不能推空 token：前端把"什么都没有"渲染成回复卡住了，用户不知道该等
    还是该重发。分两种而不是一句万能兜底——工具其实成功了还说"没查到"是
    假话，用户会照着这句去重试一件本来就查到的事。
    """
    if tool_ok:
        return "抱歉，我没能把这条信息整理清楚，您可以换个说法再问我一次。"
    return "抱歉，这项信息这次没有查到，建议稍后再试或联系人工客服。"


async def _execute_tool(
    tool_call: dict, conversation_id: int, artifacts: TurnArtifacts
) -> ToolOutcome:
    """执行一个工具调用，顺手把会话上下文摆好。

    三个例外都收在这里，编排主干不必知道它们存在：

    - **不存在的工具名。** 绑了工具不代表模型只会从里面挑，真上游偶尔会
      吐出没见过的名字。回灌一句人话，而不是让它变成 500。
    - **两个 contextvar 的 set / reset。** `create_ticket` 要读当前会话
      （spec §6.5），`query_faq` 要把引用快照写进本轮 artifacts；两者都
      不许进工具签名——进了它们就会出现在 JSON Schema 里，模型会开始给它
      编值。reset 必须在 `finally` 里：漏了它，同一个 task 复用时会话 id
      与引用会串到下一轮。
    - **`query_faq` 的超时与重试。** 它的链路（改写→检索→重排→自评）
      比普通工具长得多，超时单独给；拒答与没查到都是确定结果，重试只会
      把拒答拖成超时，所以 `max_retries=0`。
    """
    tool = TOOLS_BY_NAME.get(tool_call["name"])
    if tool is None:
        return ToolOutcome(
            tool_call_id=tool_call.get("id") or "",
            name=tool_call["name"],
            ok=False,
            content=(
                f"没有名为 {tool_call['name']} 的工具。"
                f"可用的工具是：{'、'.join(TOOLS_BY_NAME)}。"
            ),
            elapsed_ms=0,  # 没跑过工具，耗时就是 0，不编一个数字
        )
    conversation_token = set_current_conversation(conversation_id)
    artifacts_token = current_turn_artifacts.set(artifacts)
    try:
        if tool_call["name"] == "query_faq":
            return await run_tool(
                tool,
                tool_call,
                timeout_seconds=settings.rag_tool_timeout_seconds,
                max_retries=0,
            )
        return await run_tool(tool, tool_call)
    finally:
        current_turn_artifacts.reset(artifacts_token)
        current_conversation_id.reset(conversation_token)


async def _stream_reply(
    model: BaseChatModel,
    context: list[BaseMessage],
    conversation_id: int,
    queue: WriteQueue,
    session_id: str,
) -> AsyncIterator[ServerSentEvent]:
    """把上游的流转发给客户端，并在收尾时把回复投进写队列。

    **三条收尾路径（正常完成 / 上游出错 / 客户端断连）共用同一个 `finally`。**
    各写一份的话，三处判据迟早会漂移，"什么样的一轮值得写回"就成了三个
    互相矛盾的答案。

    user 消息不在这里写——它已经在依赖阶段落库了（spec §4.4）。
    """
    parts: list[str] = []
    finished = False
    try:
        # 第一轮：绑上工具，token **照推**（spec §7.1）。不缓冲的理由是无工具
        # 的轮次行为与 ch01 一模一样，零回归；有工具的轮次像真人客服先应一声，
        # 比"卡住 → 突然冒徽章 → 出答案"自然。
        #
        # 直接迭代 astream，不经 asyncio.Queue 或后台 task 中转：取消靠
        # 调用栈传导，中间隔一层任务就传不到上游，断连后它还会一直生成。
        accumulated: AIMessageChunk | None = None
        async for chunk in model.bind_tools(ALL_TOOLS).astream(context):
            # 必须自己累加：实测（spec §12 条 2）`name` / `id` **只在第一个
            # chunk 出现**，后续 chunk 的 name/id 全是 None、args 是字符串
            # 碎片。拿单个 chunk 当完整调用用，参数会是半截的。
            accumulated = chunk if accumulated is None else accumulated + chunk
            if chunk.text:
                parts.append(chunk.text)
                yield ServerSentEvent(event="token", data={"text": chunk.text})

        tool_calls = accumulated.tool_calls if accumulated is not None else []
        # 参数是**合法 JSON 但不是对象**（`null` / `[]` / `"str"`）时，
        # LangChain 把调用放进这里，`tool_calls` 里一条都没有。
        invalid_calls = (
            accumulated.invalid_tool_calls if accumulated is not None else []
        )

        first: dict | None = None
        if tool_calls:
            first = tool_calls[0]
            if len(tool_calls) > 1:
                # spec §7.2：单轮约束下只做第一个。丢弃而不是报错——模型多调
                # 一个是它的自由，不该让用户看到失败。记下来是因为"模型老想
                # 连调两个"是 ch03 要不要上 Agent 循环的信号。
                logger.warning(
                    "模型一次给了 %d 个工具调用，只执行第一个，丢弃 %r",
                    len(tool_calls),
                    [c["name"] for c in tool_calls[1:]],
                )
        elif invalid_calls:
            # **不能静默当"没调工具"。** 那样事件流里只剩一个 done，一条
            # token 都没有（实测），页面是一张空白回复卡；若第一轮已推过
            # 前言，前言还会被当成最终回答落库。按**故障**处理：推
            # tool_start / tool_end、回灌一句人话，故障照写（用户 2026-10-19
            # 的规矩只说"没找到"不落）。args 解析不出来，给个空对象让
            # AIMessage 能构造出来；模型只需要知道"这次没查成"。
            bad = invalid_calls[0]
            if len(invalid_calls) > 1:
                logger.warning(
                    "模型一次给了 %d 个非法工具调用，只处理第一个，丢弃 %r",
                    len(invalid_calls),
                    [c.get("name") for c in invalid_calls[1:]],
                )
            first = {
                "name": bad.get("name") or "未知工具",
                "args": {},
                "id": bad.get("id"),
                "type": "tool_call",
            }

        if first is not None:
            # 上游偶尔省略 id：缺了它 LangChain 会抛 KeyError 或返回裸 dict，
            # 编排在取 .content 时炸成一个内部错误（见 ensure_tool_call_id）。
            first = ensure_tool_call_id(first)
            # 本轮工具副产物（目前只有引用快照）。每轮新建一个，不跨轮复用：
            # 上一轮的引用出现在这一轮的答案里，`[n]` 就会指到别处的证据。
            artifacts = TurnArtifacts()

            yield ServerSentEvent(
                event="tool_start",
                data={"name": first["name"], "args": first["args"]},
            )
            if tool_calls:
                outcome = await _execute_tool(first, conversation_id, artifacts)
            else:
                outcome = ToolOutcome(
                    tool_call_id=first["id"],
                    name=first["name"],
                    ok=False,
                    content=(
                        f"工具 {first['name']} 的参数无法解析，这次没有查成。"
                        f"请如实告诉用户暂时查不到，不要凭常识推测。"
                    ),
                    elapsed_ms=0,  # 工具压根没执行，耗时就是 0
                )
            yield ServerSentEvent(
                event="tool_end",
                data={
                    "name": first["name"],
                    "ok": outcome.ok,
                    # 页面据此把徽章标成「没查到」而不是「已完成」——
                    # 对用户这两件事的意味不一样，别让 UI 替我们合并。
                    "not_found": outcome.not_found,
                    # 第三种"不回答"：有候选但证据不足。页面文案要与
                    # "没查到"区分开，但同样不是故障。
                    "refused": outcome.refused,
                    "elapsed_ms": outcome.elapsed_ms,
                },
            )

            # 第一轮吐的文本到此为止。它是"边说边调"的那半句，归到
            # `assistant(tool_calls)` 那一行去，**不是**最终回答——所以拿走
            # 之后要清空，后面第二轮攒的才是 `finally` 要投的东西。
            preamble = "".join(parts)
            parts.clear()

            # `query_faq` 的两种"不回答"都短路成固定话术：没查到（not_found）
            # 与证据不足（refused）。其他工具的 not_found 保持 ch02 行为——
            # 回灌给模型组织回答，不走知识库闸门。
            refuses = outcome.refused or (
                outcome.not_found and first["name"] == "query_faq"
            )

            # **两条一起投，绝不拆开。** 只写 `assistant(tool_calls)` 不写 `tool`
            # 的话，历史里就留下一个永远等不到结果的 tool_call，下一轮喂回上游
            # 是协议违规（OpenAI 要求每个 tool_call 都有对应的 tool 消息），而
            # 报错要到下一轮才出现、现场早没了。断连时这一整个 enqueue 要么都
            # 没执行、要么都执行了——批量投递天然就是原子的。
            #
            # **例外：没找到/拒答就不落（用户 2026-10-19 的规矩）。** 跳过的是
            # **整对**，不是只跳过 tool 那一条——只跳一半会留下悬空 tool_call，
            # 正好撞上上面说的协议违规。所以"没找到"这一轮的库里只剩
            # user + 最终回答两条，读回来是合法的对话；已经推给用户看过的
            # 前言只存在于页面上，不进历史。
            # **故障照写**（`ok=False`）：故障是有诊断价值的记录，
            # "没找到"只是这一轮没问到。
            #
            # **必须在推 citations 之前投队列**：客户端可能在读到引用后立刻
            # 断开，那时 `finally` 来不及再写，而这一对是真实发生过的查询。
            if outcome.not_found or outcome.refused:
                logger.info(
                    "工具 %s 没有给出可用结果（not_found=%s, refused=%s），"
                    "这一对轨迹不落库",
                    outcome.name,
                    outcome.not_found,
                    outcome.refused,
                )
            else:
                queue.enqueue(
                    [
                        MessageRow(
                            conversation_id,
                            "assistant",
                            preamble or None,  # 没有前言就是 NULL，不是空串
                            [_wire_tool_call(first)],
                            None,
                        ),
                        MessageRow(
                            conversation_id, "tool", outcome.content, None, first["id"]
                        ),
                    ]
                )

            # 引用事件紧跟 tool_end（spec §11.5），前端据此把 `[n]` 变成可点。
            # 拒答轮没有引用可给；`query_faq` 只在 ok 分支填 artifacts。
            if not refuses and artifacts.citations:
                yield ServerSentEvent(
                    event="citations",
                    data={
                        "items": [
                            {
                                "n": citation.n,
                                "chunk_id": citation.chunk_id,
                                "category": citation.category,
                                "section_path": citation.section_path,
                                "question": citation.question,
                                "answer": citation.answer,
                            }
                            for citation in artifacts.citations
                        ]
                    },
                )

            if refuses:
                # 拒答不交给模型：固定文案每次一模一样，模型自由发挥很容易
                # 又滑回"我帮您查一下"或拿常识补（spec §11.1）。
                # 前言已经推给用户看过，跟着一起落库。
                parts.append(preamble + REFUSAL_REPLY)
                yield ServerSentEvent(event="token", data={"text": REFUSAL_REPLY})
            else:
                # 第二轮：**不 bind_tools**（spec §7.3）。摘掉而不是"绑着但忽略"，
                # 是对"只做单轮"最硬的保证——模型压根无从再调。`first` 已经是
                # LangChain 的 tool_call 形状，`AIMessage` 直接吃得下。
                second_round = [
                    *context,
                    AIMessage(preamble, tool_calls=[first]),
                    ToolMessage(outcome.content, tool_call_id=first["id"]),
                ]
                async for chunk in model.astream(second_round):
                    if chunk.text:
                        parts.append(chunk.text)
                        yield ServerSentEvent(event="token", data={"text": chunk.text})

                if not parts:
                    # spec §10：摘掉工具之后模型要是没话可说，用一句兜底话术而不是
                    # 推空 token。它会被 append 进 parts，所以也会照常落库——用户
                    # 看见的就是它。
                    fallback = _fallback_reply(outcome.ok)
                    parts.append(fallback)
                    yield ServerSentEvent(event="token", data={"text": fallback})

        finished = True
    except Exception as exc:
        # 这里捕不到取消——CancelledError 继承自 BaseException，刻意不捕：
        # 取消必须继续向上抛，上游才会被掐断，否则断连后白烧 token。
        yield ServerSentEvent(event="error", data={"message": str(exc)})
    finally:
        # 全程同步操作。断连时这里任何 await 都会被同一个取消作用域立刻
        # 再次取消（已实测），写不进去还看不出哪里错了——所以走队列。
        #
        # 空回复不投：一条空的 AIMessage 会和它的 user 消息配不上对，
        # 下一轮裁剪时被当成一条真实回复计入轮次。
        text = "".join(parts)
        if text:
            queue.enqueue([MessageRow(conversation_id, "assistant", text, None, None)])

    if finished:
        yield ServerSentEvent(event="done", data={"session_id": session_id})


@router.post("/api/chat", response_class=EventSourceResponse)
async def chat(
    req: ChatRequest,
    turn: _Turn = Depends(_turn_dep),
    model: BaseChatModel = Depends(get_chat_model),
    queue: WriteQueue = Depends(get_write_queue),
):
    """逐 token 推送回复，结束时推一个 `done`。

    注意：这里是 **async 生成器函数 + `response_class=` 装饰器**，不能写成
    `return EventSourceResponse(gen())`——后者走 Starlette 的 StreamingResponse，
    它只认 str / bytes，会在第一帧抛
    `AttributeError: 'ServerSentEvent' object has no attribute 'encode'`。
    """
    async for event in _stream_reply(
        model, turn.context, turn.conversation_id, queue, req.session_id
    ):
        yield event
