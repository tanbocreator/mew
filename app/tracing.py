"""ch09 Langfuse 可观测性：client / CallbackHandler / 根 span / 子 span。

三项 `LANGFUSE_*` 配置都非空才启用；缺任一项全模块 no-op（业务零感知）。

- `turn_trace` 在 `stream_turn` / `stream_resume` 外层建根 span `chat_turn`，
  LangGraph 编译时挂的 `CallbackHandler` 产生的 span 会自动嵌在它下面；
- `update_trace_metadata` 合并到根 span 的 metadata（SDK 的 update 会覆盖
  整个 metadata key，所以每次传完整字典）；
- `trace_span` 只在活跃 turn trace 内创建子 span（评估/校准脚本的检索不污染）；
- 所有函数 best-effort：SDK 抛错只 warning，绝不把 tracing 故障抛进对话主路径。
"""

import logging
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

from langfuse import Langfuse, propagate_attributes

from app.config import settings

logger = logging.getLogger(__name__)

_client: Langfuse | None = None


@dataclass
class _TraceContext:
    span: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    client: Any = None


_trace_ctx: ContextVar[_TraceContext | None] = ContextVar(
    "trace_ctx", default=None
)


def tracing_enabled() -> bool:
    return bool(
        settings.langfuse_base_url
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    )


def _get_client() -> Langfuse:
    global _client
    if _client is None:
        _client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url,
        )
    return _client


def _make_handler():
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


def get_langfuse_handler() -> Any | None:
    """启用时返回一个新的 CallbackHandler；未启用或初始化失败返回 None。"""
    if not tracing_enabled():
        return None
    try:
        # 必须先登记显式 key 的 client：CallbackHandler.__init__ 会调 SDK 的
        # get_client()，若无实例它会按 os.environ 造一个无配置客户端（pydantic
        # 读的 .env 不写进 os.environ），导致节点/LLM/token span 静默丢失。
        _get_client()
        return _make_handler()
    except Exception as exc:  # noqa: BLE001 - tracing 初始化失败不阻断对话
        logger.warning("Langfuse CallbackHandler 初始化失败：%s", exc)
        return None


class SpanHandle:
    """`trace_span` 的返回句柄；no-op 模式下是哑对象，update 空实现。"""

    def __init__(self, span: Any = None) -> None:
        self._span = span

    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        if self._span is None:
            return
        fields: dict[str, Any] = {}
        if output is not None:
            fields["output"] = output
        if metadata is not None:
            fields["metadata"] = metadata
        if level is not None:
            fields["level"] = level
        if status_message is not None:
            fields["status_message"] = status_message
        if not fields:
            return
        try:
            self._span.update(**fields)
        except Exception as exc:  # noqa: BLE001
            logger.warning("tracing span update 失败：%s", exc)


@contextmanager
def turn_trace(
    *,
    user_id: str,
    conversation_id: int,
    turn_id: str,
    input: Any = None,
) -> Iterator[Any | None]:
    """一轮请求的根 span。初始化失败时降级为 yield None，不影响业务。"""
    if not tracing_enabled():
        yield None
        return

    stack = ExitStack()
    token = None
    try:
        client = _get_client()
        stack.enter_context(
            propagate_attributes(
                user_id=user_id or None,
                session_id=str(conversation_id),
                trace_name="chat_turn",
            )
        )
        span = stack.enter_context(
            client.start_as_current_observation(
                as_type="span",
                name="chat_turn",
                input=input,
                metadata={
                    "conversation_id": conversation_id,
                    "turn_id": turn_id,
                },
            )
        )
        metadata = {"conversation_id": conversation_id, "turn_id": turn_id}
        token = _trace_ctx.set(
            _TraceContext(span=span, metadata=metadata, client=client)
        )
    except Exception as exc:  # noqa: BLE001 - tracing 初始化失败降级 no-op
        logger.warning("Langfuse turn_trace 初始化失败，降级 no-op：%s", exc)
        try:
            stack.close()
        except Exception:  # noqa: BLE001
            pass
        yield None
        return

    try:
        yield span
    finally:
        if token is not None:
            _trace_ctx.reset(token)
        try:
            stack.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse turn_trace 收尾失败：%s", exc)


def update_trace_metadata(**fields: Any) -> None:
    """把字段合并进活跃根 span 的 metadata（无活跃 trace 时 no-op）。"""
    ctx = _trace_ctx.get()
    if ctx is None:
        return
    try:
        ctx.metadata.update(fields)
        ctx.span.update(metadata=dict(ctx.metadata))
    except Exception as exc:  # noqa: BLE001
        logger.warning("tracing metadata 更新失败：%s", exc)


@contextmanager
def trace_span(
    name: str,
    input: Any = None,
    *,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """活跃 turn trace 内的子 span；不在 trace 内或未启用时 no-op。"""
    ctx = _trace_ctx.get()
    if not tracing_enabled() or ctx is None:
        yield SpanHandle()
        return

    stack = ExitStack()
    try:
        span = stack.enter_context(
            ctx.client.start_as_current_observation(
                as_type="span",
                name=name,
                input=input,
                metadata=metadata,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("tracing 子 span 创建失败，降级 no-op：%s", exc)
        try:
            stack.close()
        except Exception:  # noqa: BLE001
            pass
        yield SpanHandle()
        return

    handle = SpanHandle(span)
    try:
        yield handle
    except Exception as exc:
        handle.update(level="ERROR", status_message=str(exc))
        raise
    finally:
        try:
            stack.close()
        except Exception as close_exc:  # noqa: BLE001
            logger.warning("tracing 子 span 收尾失败：%s", close_exc)


def flush_tracing() -> None:
    """进程关闭前尽力把缓冲事件刷出去。"""
    if not tracing_enabled():
        return
    try:
        client = _get_client()
        if client is not None:
            client.flush()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse flush 失败：%s", exc)
