"""`POST /api/extract`：把一段售后描述抽成固定字段。

和非流式的普通接口没有区别——唯一值得记的是 502 / 500 的分工（spec §10）：

- 上游 401 / 超时 / 断流 → **502**。用 502 而不是 500，是因为问题不在本服务，
  502 Bad Gateway 比「内部错误」更准确地告诉调用方该找谁。
- 模型返回了但内容不符合 schema → **500**，并把原始输出带回去。这一条不是
  给用户看的，是给排查的人看的：不带上原文，就只能看到一句「解析失败」。
"""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from langchain_core.language_models import BaseChatModel

from app.llm import get_chat_model
from app.prompts.extraction import EXTRACTION_PROMPT
from app.schemas import AfterSalesInfo, ExtractRequest

router = APIRouter()

# 实测选定的方法（见 dev-notes/ch01.md）。DeepSeek V4 默认开 thinking，而
# thinking 模式下上游拒绝强制 tool_choice，function_calling 会直接 400；
# 用 .env 里的 LLM_EXTRA_BODY 关掉 thinking 之后，它是三种方法里唯一可用的。
# 换上游时如果这个方法不通，这里是第一个要改的地方。
_STRUCTURED_METHOD = "function_calling"


@router.post("/api/extract", response_model=AfterSalesInfo)
async def extract(
    req: ExtractRequest, model: BaseChatModel = Depends(get_chat_model)
):
    """返回 `AfterSalesInfo` 的 JSON。

    模型经 `Depends` 注入，是为了让测试能用 `dependency_overrides` 换掉它——
    换成参数默认值或模块级调用就换不掉了。
    """
    structured = model.with_structured_output(
        AfterSalesInfo, method=_STRUCTURED_METHOD
    )
    try:
        # 必须 ainvoke：本路由是 async，同步 invoke 会阻塞整个事件循环。
        result = await structured.ainvoke(
            EXTRACTION_PROMPT.format_messages(text=req.text)
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"上游调用失败：{exc}") from exc

    if not isinstance(result, AfterSalesInfo):
        # 错误体平铺在顶层而不是塞进 detail：调用方要能在不解包的情况下
        # 直接取到 raw。嵌套一层就只是把 FastAPI 的内部信封暴露出去而已。
        return JSONResponse(
            status_code=500,
            content={
                "error": "模型返回的内容不符合 AfterSalesInfo schema",
                "raw": repr(result),
            },
        )

    return JSONResponse(content=result.model_dump(mode="json"))
