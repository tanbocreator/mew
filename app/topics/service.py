"""ch10 主题分类推理服务（独立 FastAPI 进程，ONNX Runtime CPU）。

启动：`uv run uvicorn app.topics.service:app --host 127.0.0.1 --port 9103`
主应用、批处理、管理页都不加载模型权重，只经 HTTP 调本服务。
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.topics import taxonomy
from app.topics.classifier import OnnxTopicClassifier
from app.topics.text_clean import clean_rules

MAX_BATCH_SIZE = 64
MAX_TEXT_CHARS = 512


class ClassifyRequest(BaseModel):
    texts: list[str]


def create_app(classifier=None) -> FastAPI:
    """建服务实例；测试可注入 FakeClassifier，不碰真实 ONNX 文件。"""

    @asynccontextmanager
    async def lifespan(service_app: FastAPI) -> AsyncIterator[None]:
        if service_app.state.classifier is None:
            # 目录/文件缺失或 labels 不一致直接抛出，启动失败，不静默降级
            service_app.state.classifier = OnnxTopicClassifier(
                settings.topic_model_dir
            )
        yield

    service_app = FastAPI(
        title="Mew 主题分类推理服务", version="0.1.0", lifespan=lifespan
    )
    service_app.state.classifier = classifier

    @service_app.get("/health")
    async def health() -> dict:
        clf = service_app.state.classifier
        loaded = clf is not None
        return {
            "status": "ok",
            "model_loaded": loaded,
            "labels": len(clf.labels) if loaded else 0,
            "threshold": clf.threshold if loaded else None,
        }

    @service_app.post("/classify")
    async def classify(req: ClassifyRequest) -> dict:
        texts = req.texts
        if not (1 <= len(texts) <= MAX_BATCH_SIZE):
            raise HTTPException(
                status_code=400,
                detail=f"texts 条数必须在 1..{MAX_BATCH_SIZE} 之间",
            )
        cleaned: list[str] = []
        for index, text in enumerate(texts):
            if not text.strip():
                raise HTTPException(
                    status_code=400, detail=f"第 {index} 条文本为空"
                )
            if len(text) > MAX_TEXT_CHARS:
                raise HTTPException(
                    status_code=400,
                    detail=f"第 {index} 条文本超过 {MAX_TEXT_CHARS} 字符",
                )
            normalized = clean_rules(text)
            if not normalized.strip():
                raise HTTPException(
                    status_code=400, detail=f"第 {index} 条文本清洗后为空"
                )
            cleaned.append(normalized)

        clf = service_app.state.classifier
        if clf is None:
            raise HTTPException(status_code=503, detail="模型尚未加载")
        outputs = await asyncio.to_thread(clf.predict, cleaned)
        if len(outputs) != len(cleaned):
            raise HTTPException(
                status_code=500, detail="模型返回条数与输入不一致"
            )
        results = []
        for output in outputs:
            probabilities = {
                name: round(float(output.probabilities.get(name, 0.0)), 4)
                for name in taxonomy.LABELS
            }
            results.append(
                {"labels": list(output.labels), "probabilities": probabilities}
            )
        return {"results": results}

    return service_app


app = create_app()
