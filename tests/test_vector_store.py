"""Milvus 适配器：建集合/校验维度、upsert 形状、COSINE 检索与错误分类。

假客户端只实现适配器用到的 async 方法；测试不打真 Milvus。
真连通性由 `scripts/smoke_milvus.py` 验。
"""

import pytest

from app.rag.vector_store import (
    MilvusUnavailableError,
    MilvusVectorStore,
    RagConfigError,
    RagNotReadyError,
    VectorHit,
)


class FakeMilvus:
    def __init__(self, *, exists=False, dim=4, hits=()):
        self.exists = exists
        self.dim = dim
        self.hits = list(hits)
        self.created = []
        self.upserted = []
        self.searched = []
        self.deleted = []
        self.dropped = []
        self.closed = False

    async def has_collection(self, name):
        return self.exists

    async def create_collection(self, **kwargs):
        self.created.append(kwargs)
        self.exists = True

    async def describe_collection(self, name):
        return {
            "fields": [
                {"name": "id", "type": "INT64"},
                {"name": "vector", "type": "FLOAT_VECTOR", "params": {"dim": self.dim}},
            ]
        }

    async def upsert(self, name, data):
        self.upserted.append(data)

    async def search(self, name, **kwargs):
        self.searched.append(kwargs)
        return [self.hits]

    async def delete(self, name, ids):
        self.deleted.append(list(ids))

    async def drop_collection(self, name):
        self.dropped.append(name)
        self.exists = False

    async def close(self):
        self.closed = True


def _store(fake, *, dim=4, collection="knowledge"):
    return MilvusVectorStore(
        uri="http://x:19530", collection=collection, dim=dim, client=fake
    )


@pytest.mark.asyncio
async def test_ensure_collection_creates_with_cosine_and_dim():
    fake = FakeMilvus(exists=False)
    store = _store(fake, dim=4)
    await store.ensure_collection()

    created = fake.created[0]
    assert created["collection_name"] == "knowledge"
    assert created["dimension"] == 4
    assert created["primary_field_name"] == "id"
    assert created["vector_field_name"] == "vector"
    assert created["metric_type"] == "COSINE"
    assert created["auto_id"] is False
    # 一致性要同时落在集合和每次检索上：只在客户端构造时给一次，
    # pymilvus 3.x 的 fast client **不会**把它带到 search 请求里，
    # 于是刚写入的向量可能搜不到（实测 8 次里偶发 1-4 次空结果）。
    assert created["consistency_level"] == "Strong"


@pytest.mark.asyncio
async def test_ensure_collection_accepts_matching_dim():
    fake = FakeMilvus(exists=True, dim=4)
    store = _store(fake, dim=4)
    await store.ensure_collection()
    assert fake.created == []


@pytest.mark.asyncio
async def test_existing_wrong_dim_raises_config_error():
    fake = FakeMilvus(exists=True, dim=8)
    store = _store(fake, dim=4)
    with pytest.raises(RagConfigError) as excinfo:
        await store.ensure_collection()
    assert "--reset" in str(excinfo.value)


@pytest.mark.asyncio
async def test_existing_missing_vector_field_raises_config_error():
    fake = FakeMilvus(exists=True)

    async def describe(name):
        return {"fields": [{"name": "id", "type": "INT64"}]}

    fake.describe_collection = describe
    store = _store(fake, dim=4)
    with pytest.raises(RagConfigError):
        await store.ensure_collection()


@pytest.mark.asyncio
async def test_search_missing_collection_raises_not_ready():
    fake = FakeMilvus(exists=False)
    store = _store(fake)
    with pytest.raises(RagNotReadyError):
        await store.search([1.0, 0.0, 0.0, 0.0], limit=3)
    assert fake.created == []


@pytest.mark.asyncio
async def test_upsert_shape():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    await store.upsert([(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0, 0.0])])
    assert fake.upserted[0] == [
        {"id": 1, "vector": [1.0, 0.0, 0.0, 0.0]},
        {"id": 2, "vector": [0.0, 1.0, 0.0, 0.0]},
    ]


@pytest.mark.asyncio
async def test_upsert_empty_is_noop():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    await store.upsert([])
    assert fake.upserted == []


@pytest.mark.asyncio
async def test_search_returns_sorted_hits():
    fake = FakeMilvus(
        exists=True,
        hits=[{"id": 2, "distance": 0.5}, {"id": 1, "distance": 0.9}],
    )
    store = _store(fake)
    hits = await store.search([1.0, 0.0, 0.0, 0.0], limit=2)
    assert hits == [VectorHit(id=1, score=0.9), VectorHit(id=2, score=0.5)]


@pytest.mark.asyncio
async def test_search_passes_cosine_params_and_limit():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    await store.search([0.1, 0.2, 0.3, 0.4], limit=3)

    kwargs = fake.searched[0]
    assert kwargs["data"] == [[0.1, 0.2, 0.3, 0.4]]
    assert kwargs["anns_field"] == "vector"
    assert kwargs["search_params"] == {"metric_type": "COSINE"}
    assert kwargs["limit"] == 3
    assert kwargs["consistency_level"] == "Strong"


@pytest.mark.asyncio
async def test_delete_and_drop():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    await store.delete([1, 2])
    assert fake.deleted == [[1, 2]]

    await store.drop()
    assert fake.dropped == ["knowledge"]
    assert fake.exists is False


@pytest.mark.asyncio
async def test_milvus_call_failure_wraps_unavailable():
    fake = FakeMilvus(exists=True)
    store = _store(fake)

    async def boom(name, data):
        raise RuntimeError("connection reset")

    fake.upsert = boom
    with pytest.raises(MilvusUnavailableError):
        await store.upsert([(1, [1.0, 0.0, 0.0, 0.0])])


@pytest.mark.asyncio
async def test_close_handles_async_close():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    await store.close()
    assert fake.closed is True


def test_client_gets_uri_token_and_consistency(monkeypatch):
    captured = {}

    class _CapturingClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("app.rag.vector_store.AsyncMilvusClient", _CapturingClient)
    MilvusVectorStore(
        uri="http://milvus:19530",
        token="secret",
        collection="knowledge",
        dim=4,
        consistency_level="Strong",
    )
    assert captured["uri"] == "http://milvus:19530"
    assert captured["token"] == "secret"
    assert captured["consistency_level"] == "Strong"
