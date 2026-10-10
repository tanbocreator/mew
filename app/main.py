"""FastAPI 应用装配。

只做装配：建 app、挂路由、加健康检查。业务逻辑都在 `app/routers/` 下面。
"""

from fastapi import FastAPI

from app.routers import chat, extract

app = FastAPI(title="Mew help 智能客服", version="0.1.0")
app.include_router(chat.router)
app.include_router(extract.router)


@app.get("/health")
async def health() -> dict[str, str]:
    """给部署和冒烟脚本用：进程活着就返回 200，不碰上游。"""
    return {"status": "ok"}
