"""`POST /api/chat`：SSE 流式对话 + 落库。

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
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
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
    render_system_message,
)
from app.repositories.conversations import create_conversation
from app.repositories.messages import MessageRow, append_many, recent
from app.schemas import ChatRequest
from app.write_queue import WriteQueue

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
        # 直接迭代 astream，不经 asyncio.Queue 或后台 task 中转：取消靠
        # 调用栈传导，中间隔一层任务就传不到上游，断连后它还会一直生成。
        async for chunk in model.astream(context):
            if chunk.text:
                parts.append(chunk.text)
                yield ServerSentEvent(event="token", data={"text": chunk.text})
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
