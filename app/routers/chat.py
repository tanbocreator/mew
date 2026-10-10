"""`POST /api/chat`：SSE 流式对话。

三段结构，缺一不可：

- `_context_dep` 在**依赖里**做裁剪。spec §10 要求超预算返真正的 400，
  而生成器一旦开始 yield，HTTP 状态码就已经发出去了、再也改不了。
  FastAPI 的依赖在响应体开始发送之前解析，所以 `HTTPException` 在那里
  抛出才拿得到 400（已用探针实测）。
- `_stream_reply` 是生成器主体，**刻意抽成模块级函数**：TestClient 没法
  在流中途掐断，断连路径只能靠直接驱动它来测。
- `chat` 是路由，薄薄一层转发。
"""

from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from app.config import settings
from app.llm import get_chat_model
from app.memory import (
    ContextOverflowError,
    SessionStore,
    build_context,
    get_session_store,
)
from app.prompts.customer_service import (
    DEFAULT_BRAND_NAME,
    DEFAULT_BUSINESS_SCOPE,
    render_system_message,
)
from app.schemas import ChatRequest

router = APIRouter()


async def _context_dep(
    req: ChatRequest, store: SessionStore = Depends(get_session_store)
) -> list[BaseMessage]:
    system_prompt = render_system_message(
        brand_name=DEFAULT_BRAND_NAME, business_scope=DEFAULT_BUSINESS_SCOPE
    )
    try:
        return build_context(
            store.history(req.session_id),
            req.message,
            system_prompt=system_prompt.content,
            budget=settings.context_token_budget,
            min_keep_turns=settings.min_keep_turns,
        )
    except ContextOverflowError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _stream_reply(
    model: BaseChatModel,
    context: list[BaseMessage],
    store: SessionStore,
    session_id: str,
    user_message: str,
) -> AsyncIterator[ServerSentEvent]:
    """把上游的流转发给客户端，并在收尾时写回历史。

    **三条收尾路径（正常完成 / 上游出错 / 客户端断连）共用同一个 `finally`。**
    各写一份的话，三处判据迟早会漂移，"什么样的一轮值得写回"就成了三个
    互相矛盾的答案。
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
        # 再次取消（已实测），写不进去还看不出哪里错了。
        #
        # 空回复不写：一条空的 AIMessage 会和它的 user 消息配不上对，
        # 下一轮裁剪时被当成一条真实回复计入轮次。
        text = "".join(parts)
        if text:
            store.append(session_id, user_message, text)

    if finished:
        yield ServerSentEvent(event="done", data={"session_id": session_id})


@router.post("/api/chat", response_class=EventSourceResponse)
async def chat(
    req: ChatRequest,
    context: list[BaseMessage] = Depends(_context_dep),
    model: BaseChatModel = Depends(get_chat_model),
    store: SessionStore = Depends(get_session_store),
):
    """逐 token 推送回复，结束时推一个 `done`。

    注意：这里是 **async 生成器函数 + `response_class=` 装饰器**，不能写成
    `return EventSourceResponse(gen())`——后者走 Starlette 的 StreamingResponse，
    它只认 str / bytes，会在第一帧抛
    `AttributeError: 'ServerSentEvent' object has no attribute 'encode'`。
    """
    async for event in _stream_reply(
        model, context, store, req.session_id, req.message
    ):
        yield event
