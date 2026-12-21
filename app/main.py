"""FastAPI 应用装配。

只做装配：建 app、挂路由、加健康检查、把聊天页放到根路径，外加进程级资源
（写队列与数据库引擎）的起停。业务逻辑都在 `app/routers/` 下面。
"""

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.agent.runtime import agent_runtime
from app.config import settings
from app.context.budget import (
    ContextBudgetError,
    compute_budget,
    estimate_static_prompt_tokens,
)
from app.context.observability import log_budget
from app.context.summary import SummaryTaskManager
from app.db import async_session_factory, engine
from app.eval_scheduler import EvalScheduler
from app.flywheel import FlywheelWorker
from app.llm import get_chat_model
from app.logging_setup import configure_logging
from app.rag.lifecycle import close_rag_clients, warmup_rag
from app.routers import (
    actions,
    chat,
    conversations,
    eval_runs,
    extract,
    feedback,
    review,
    topics,
)
from app.tools.catalog import catalog
from app.topics.client import TopicClient
from app.topics.worker import TopicWorker
from app.tracing import flush_tracing
from app.write_queue import WriteQueue

logger = logging.getLogger(__name__)

# 用 __file__ 定位而不是相对路径：相对路径依赖启动时的工作目录，
# 从别的目录起 uvicorn 就会 404，而那个错很难一眼看出来。
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """进程级资源的起停：写队列 → 检查点/图 → RAG → 数据库引擎。

    **关闭顺序是"先 drain、再关图、最后 dispose"，不能反。** 反过来的话，
    队列里最后几条会对着一个已经关掉的引擎写；检查点先关则可能丢掉正在
    收尾的图状态。

    用 `try/finally` 而不是把清理直接写在 `yield` 后面：lifespan 里抛异常时，
    yield 之后的代码会被跳过，而那种时候恰恰最需要把已入队的东西落下去。
    """
    configure_logging(settings.log_file)
    app.state.topic_worker = None
    try:
        base_budget = compute_budget()
    except ContextBudgetError as exc:
        logger.error("上下文预算不足：%s", exc)
    else:
        log_budget(base_budget)
        actual_static = estimate_static_prompt_tokens(
            settings.agent_max_steps
        )
        logger.info(
            "context_budget.actual static_estimate=%d reserve=%d",
            actual_static,
            settings.context_system_reserve_tokens,
        )
        if actual_static > settings.context_system_reserve_tokens:
            logger.warning(
                "静态 System + 工具定义估算 %d 超过预留 %d；"
                "请重跑预算校准",
                actual_static,
                settings.context_system_reserve_tokens,
            )
        if base_budget.layer1_budget < settings.context_turn_tokens:
            logger.warning(
                "上下文预算不足：层1 连一轮稳态（%d token）都装不下",
                settings.context_turn_tokens,
            )

    queue = WriteQueue(async_session_factory)
    queue.start()
    app.state.write_queue = queue
    summary_manager = SummaryTaskManager(
        async_session_factory,
        get_chat_model,
        timeout=settings.summary_timeout_seconds,
        max_output_tokens=settings.summary_max_output_tokens,
        max_chars=settings.summary_max_chars,
    )
    app.state.summary_manager = summary_manager

    flywheel_worker = None
    topic_worker = None
    eval_scheduler = None
    checkpointer_stack = AsyncExitStack()
    try:
        if settings.flywheel_enabled:
            flywheel_worker = FlywheelWorker(
                async_session_factory,
                get_chat_model,
                poll_interval=settings.flywheel_poll_interval_seconds,
                batch_size=settings.flywheel_batch_size,
                timeout=settings.flywheel_llm_timeout_seconds,
            )
            app.state.flywheel_worker = flywheel_worker
            flywheel_worker.start()
        if settings.topics_enabled:
            topic_worker = TopicWorker(
                async_session_factory,
                lambda: TopicClient(),
                poll_interval=settings.topics_poll_interval_seconds,
                batch_min_size=settings.topics_batch_min_size,
                batch_size=settings.topics_batch_size,
            )
            app.state.topic_worker = topic_worker
            topic_worker.start()
        if settings.eval_schedule_enabled:
            eval_scheduler = EvalScheduler(
                interval_hours=settings.eval_schedule_interval_hours
            )
            app.state.eval_scheduler = eval_scheduler
            eval_scheduler.start()
        # 检查点/图先建：建不起来是配置错误，应该当场暴露。测试用 patch
        # `app.main.agent_runtime` 绕开真模型与 data/ 文件。
        app.state.agent_graph = await checkpointer_stack.enter_async_context(
            agent_runtime()
        )
        # ch08：启动时发现一次 MCP 工具清单（best-effort，失败只 warning）。
        try:
            await catalog.refresh()
        except Exception as exc:  # noqa: BLE001 - 发现失败不阻断起服务
            logger.warning("启动时 MCP 工具发现失败：%s", exc)
        logger.info(
            "tools.loaded count=%d names=%s",
            len(catalog.specs()),
            [spec.name for spec in catalog.specs()],
        )
        # 预热失败只 warning（见 app/rag/lifecycle.py）：Ollama 没起时
        # 聊天、订单、工单照常可用，不能因为 RAG 把进程起不来。
        await warmup_rag()
        yield
    finally:
        # 关闭顺序：飞轮 worker → 评估定时器 → 写队列 → 摘要任务 → 关
        # Milvus/嵌入 → 关检查点 → flush tracing → dispose。后台任务要写库，
        # 必须赶在引擎 dispose 之前收尾；多层 finally 保证任何一步抛异常，
        # 后面几步都照跑。
        try:
            try:
                if flywheel_worker is not None:
                    await flywheel_worker.stop()
            finally:
                try:
                    if topic_worker is not None:
                        await topic_worker.stop()
                finally:
                    if eval_scheduler is not None:
                        await eval_scheduler.stop()
        finally:
            try:
                await queue.drain()
            finally:
                try:
                    await summary_manager.drain()
                finally:
                    try:
                        await close_rag_clients()
                    finally:
                        try:
                            await checkpointer_stack.aclose()
                        finally:
                            try:
                                flush_tracing()
                            finally:
                                await engine.dispose()


app = FastAPI(title="Mew help 智能客服", version="0.1.0", lifespan=lifespan)
app.include_router(chat.router)
app.include_router(extract.router)
app.include_router(actions.router)
app.include_router(conversations.router)
app.include_router(feedback.router)
app.include_router(review.router)
app.include_router(eval_runs.router)
app.include_router(topics.router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """参数校验失败返 400，而不是 FastAPI 默认的 422。

    spec §10 只给「请求在流开始前被拒」一种状态码：参数错误 400、上下文
    超预算也是 400。客户端因此不必去区分 400 和 422 这两件同一件事——
    它们都意味着"没打到上游，改请求再试"。

    错误体保持 FastAPI 原样，字段级信息一条不少。
    """
    return JSONResponse(status_code=400, content={"detail": jsonable_encoder(exc.errors())})


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """聊天页。放在根路径，起服务就能直接打开。"""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/admin", include_in_schema=False)
async def admin() -> FileResponse:
    """审核后台管理页：待审队列 + 评估趋势。"""
    return FileResponse(STATIC_DIR / "admin.html")


@app.get("/admin/topics", include_in_schema=False)
async def admin_topics() -> FileResponse:
    """主题分布页：17 类多标签主题归类结果柱状图。"""
    return FileResponse(STATIC_DIR / "topics.html")


@app.get("/health")
async def health() -> dict[str, str]:
    """给部署和冒烟脚本用：进程活着就返回 200，不碰上游。"""
    return {"status": "ok"}
