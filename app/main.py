"""FastAPI 应用装配。

只做装配：建 app、挂路由、加健康检查、把聊天页放到根路径。
业务逻辑都在 `app/routers/` 下面。
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.routers import chat, extract

# 用 __file__ 定位而不是相对路径：相对路径依赖启动时的工作目录，
# 从别的目录起 uvicorn 就会 404，而那个错很难一眼看出来。
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Mew help 智能客服", version="0.1.0")
app.include_router(chat.router)
app.include_router(extract.router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """聊天页。放在根路径，起服务就能直接打开。"""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    """给部署和冒烟脚本用：进程活着就返回 200，不碰上游。"""
    return {"status": "ok"}
