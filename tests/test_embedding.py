"""嵌入客户端：分批、按 index 排序、L2 归一化、维度/条数校验与错误包装。

假客户端只实现 `embeddings.create` 和 `close`——被测代码真正用到的
就这两个方法，冒充完整 OpenAI SDK 会把测试绑到它的内部接口上。
"""

from types import SimpleNamespace

import pytest

from app.rag.embedding import (
    EmbeddingDimensionError,
    EmbeddingError,
    OpenAICompatibleEmbedder,
    cosine,
)


class _FakeEmbeddings:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        vectors = self.fn(kwargs["input"])
        data = [
            SimpleNamespace(index=i, embedding=v)
            for i, v in enumerate(vectors)
        ]
        return SimpleNamespace(data=list(reversed(data)))  # 故意乱序，逼适配器按 index 排


class _FakeClient:
    def __init__(self, fn):
        self.embeddings = _FakeEmbeddings(fn)
        self.closed = False

    async def close(self):
        self.closed = True


def _embedder(fn, *, dim=4, batch_size=16):
    fake = _FakeClient(fn)
    return (
        OpenAICompatibleEmbedder(
            base_url="http://x",
            api_key="k",
            model="m",
            dim=dim,
            batch_size=batch_size,
            client=fake,
        ),
        fake,
    )


@pytest.mark.asyncio
async def test_empty_input_returns_empty_without_calling_api():
    embedder, fake = _embedder(lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts])
    assert await embedder.embed_documents([]) == []
    assert fake.embeddings.calls == []


@pytest.mark.asyncio
async def test_batches_and_preserves_input_order():
    # 第二个分量编码序号；L2 归一化后仍保留比例，用它验证顺序而不是原始值
    def fn(texts):
        return [[1.0, float(ord(t) - ord("a") + 1), 0.0, 0.0] for t in texts]

    embedder, fake = _embedder(fn, batch_size=2)
    result = await embedder.embed_documents(["a", "b", "c", "d", "e"])
    assert len(fake.embeddings.calls) == 3
    assert [v[1] / v[0] for v in result] == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.mark.asyncio
async def test_l2_normalizes_each_vector():
    embedder, _ = _embedder(lambda texts: [[3.0, 4.0, 0.0, 0.0] for _ in texts])
    [vector] = await embedder.embed_documents(["x"])
    assert vector == pytest.approx([0.6, 0.8, 0.0, 0.0])


@pytest.mark.asyncio
async def test_dimension_mismatch_raises_dimension_error():
    embedder, _ = _embedder(lambda texts: [[1.0, 0.0, 0.0] for _ in texts], dim=4)
    with pytest.raises(EmbeddingDimensionError):
        await embedder.embed_documents(["x"])


@pytest.mark.asyncio
async def test_count_mismatch_raises_embedding_error():
    embedder, _ = _embedder(lambda texts: [], dim=4)
    with pytest.raises(EmbeddingError):
        await embedder.embed_documents(["x"])


@pytest.mark.asyncio
async def test_api_error_is_wrapped():
    async def fail(**kwargs):
        raise RuntimeError("boom")

    fake = _FakeClient(lambda texts: [])
    fake.embeddings.create = fail
    embedder = OpenAICompatibleEmbedder(
        base_url="http://x", api_key="k", model="m", dim=4, client=fake
    )
    with pytest.raises(EmbeddingError):
        await embedder.embed_documents(["x"])


@pytest.mark.asyncio
async def test_warmup_calls_embed_and_close_closes_client():
    embedder, fake = _embedder(lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts])
    await embedder.warmup()
    assert len(fake.embeddings.calls) == 1
    await embedder.close()
    assert fake.closed is True


def test_cosine_known_values():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
