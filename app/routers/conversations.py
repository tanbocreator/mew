"""多会话只读接口（ch07 spec §13.2）。

两个 GET 都不改库：侧栏列表（首问预览 + 已摘要 + 新在前）与单会话历史。
归属不匹配统一 404，不泄露「这个 id 存在但不属于你」。
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import get_session
from app.repositories.conversations import get_for_user, list_for_user
from app.repositories.messages import list_for_conversation

router = APIRouter()

_PREVIEW_CHARS = 30


def _clean_user_id(user_id: str) -> str:
    cleaned = user_id.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="user_id 不能为空")
    return cleaned


def _iso(value):
    return value.isoformat() if value is not None else None


def _preview(text: str | None) -> str:
    text = text or ""
    if len(text) > _PREVIEW_CHARS:
        return text[:_PREVIEW_CHARS] + "…"
    return text


@router.get("/api/conversations")
async def list_conversations(
    user_id: str = Query(min_length=1),
    session: AsyncSession = Depends(get_session),
) -> dict:
    """该用户全部会话，新在前；首问预览 + 已摘要标记。"""
    user_id = _clean_user_id(user_id)
    rows = await list_for_user(
        session, user_id, settings.conversation_list_limit
    )
    return {
        "items": [
            {
                "id": row.id,
                "preview": _preview(row.preview),
                "updated_at": _iso(row.updated_at),
                "summarized": row.summarized,
                "status": row.status,
            }
            for row in rows
        ]
    }


@router.get("/api/conversations/{conversation_id}/messages")
async def list_messages(
    conversation_id: int,
    user_id: str = Query(min_length=1),
    session: AsyncSession = Depends(get_session),
) -> dict:
    """按 id 正序回载历史；归属不匹配/不存在一律 404。"""
    user_id = _clean_user_id(user_id)
    conv = await get_for_user(session, conversation_id, user_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    rows = await list_for_conversation(
        session, conversation_id, settings.conversation_history_limit
    )
    return {
        "items": [
            {
                "id": row.id,
                "role": row.role,
                "content": row.content,
                "created_at": _iso(row.created_at),
            }
            for row in rows
        ]
    }
