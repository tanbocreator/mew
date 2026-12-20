"""ch10 lifespan：TopicWorker 启停与关闭顺序（在 engine.dispose 之前）。"""

import pytest

import app.main as main_module
from app.config import settings


@pytest.mark.asyncio
async def test_topic_worker_starts_and_stops_before_dispose(
    monkeypatch, sqlite_session_factory
):
    order: list[str] = []

    class FakeTopicWorker:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            order.append("topic_start")

        async def stop(self):
            order.append("topic_stop")

    class FakeEngine:
        async def dispose(self):
            order.append("dispose")

    monkeypatch.setattr(settings, "topics_enabled", True)
    monkeypatch.setattr(main_module, "TopicWorker", FakeTopicWorker)
    monkeypatch.setattr(
        main_module, "async_session_factory", sqlite_session_factory
    )
    monkeypatch.setattr(main_module, "engine", FakeEngine())

    async with main_module.app.router.lifespan_context(main_module.app):
        pass

    assert "topic_start" in order
    assert "topic_stop" in order
    assert order.index("topic_start") < order.index("topic_stop")
    assert order.index("topic_stop") < order.index("dispose")


@pytest.mark.asyncio
async def test_topic_worker_disabled_by_default(monkeypatch, sqlite_session_factory):
    assert settings.topics_enabled is False
    monkeypatch.setattr(
        main_module, "async_session_factory", sqlite_session_factory
    )
    async with main_module.app.router.lifespan_context(main_module.app):
        pass
    assert getattr(main_module.app.state, "topic_worker", None) is None
