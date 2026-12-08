"""日志文件：UTF-8、目录自建、同路径不重复加 handler（ch07 spec §12.1）。"""

import logging

import pytest

from app.logging_setup import configure_logging


@pytest.fixture
def clean_new_handlers():
    root = logging.getLogger()
    before = set(root.handlers)
    yield
    for handler in list(root.handlers):
        if handler not in before:
            root.removeHandler(handler)
            handler.close()


def _file_handlers_for(path) -> list[logging.FileHandler]:
    target = str(path.resolve())
    return [
        handler
        for handler in logging.getLogger().handlers
        if isinstance(handler, logging.FileHandler)
        and handler.baseFilename == target
    ]


def test_configure_logging_writes_utf8_and_is_idempotent(
    tmp_path, clean_new_handlers
):
    path = tmp_path / "app.log"

    configure_logging(str(path))
    configure_logging(str(path))
    logging.getLogger("app.context").info("history_ctx 测试中文")
    for handler in logging.getLogger().handlers:
        handler.flush()

    text = path.read_text(encoding="utf-8")
    assert "history_ctx 测试中文" in text
    assert len(_file_handlers_for(path)) == 1


def test_configure_logging_creates_parent_directory(tmp_path, clean_new_handlers):
    path = tmp_path / "nested" / "deeper" / "app.log"

    configure_logging(str(path))
    logging.getLogger("app.context").info("context_budget 启动")
    for handler in logging.getLogger().handlers:
        handler.flush()

    assert path.exists()
    assert "context_budget 启动" in path.read_text(encoding="utf-8")


def test_configure_logging_without_file_adds_no_file_handler(clean_new_handlers):
    root = logging.getLogger()
    before = [h for h in root.handlers if isinstance(h, logging.FileHandler)]

    configure_logging(None)

    after = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
    assert after == before
