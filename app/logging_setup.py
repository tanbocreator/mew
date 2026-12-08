"""进程日志配置（ch07 spec §12.1）。

`log/app.log` 是本章验收要 grep 的证据来源：`model_ctx` / `history_ctx` /
`summary *` / `层1 降级` 都写到这里。配置要满足三件事：

- UTF-8（Windows 控制台默认 GBK，中文日志不能炸）；
- 同路径不重复加 handler（lifespan 在 TestClient 里可能进多次）；
- 目录/文件建不出来只 warning，不阻断起服务——日志是观测，不是业务。
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
_MAX_BYTES = 10 * 1024 * 1024
_BACKUPS = 3


def configure_logging(log_file: str | None = None) -> None:
    """配置根 logger：控制台 + 可选滚动文件。幂等。"""
    root = logging.getLogger()
    if not root.handlers:
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(console)

    # pytest/uvicorn 可能把根 logger 留在 WARNING；app 的 INFO 观测要看得见。
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)

    if not log_file:
        return

    target = str(Path(log_file).resolve())
    for handler in root.handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and handler.baseFilename == target
        ):
            return

    try:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            target,
            maxBytes=_MAX_BYTES,
            backupCount=_BACKUPS,
            encoding="utf-8",
        )
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "日志文件 %s 打不开，只保留控制台输出：%s", target, exc
        )
        return

    handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(handler)
