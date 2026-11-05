"""Milvus 适配器 v2：建集合（六字段 + BM25 Function）、校验、双路检索与 RRF。

假客户端只实现适配器用到的 async 方法；测试不打真 Milvus。
真连通性由 `scripts/smoke_milvus.py` 与 `scripts/smoke_hybrid.py` 验。
"""

import pytest

from app.rag.vector_store import (
    MilvusUnavailableError,
    MilvusVectorStore,
    RagConfigError,
    RagNotReadyError,
    VectorDocument,
    VectorHit,
)

V2_FIELDS = ("id", "dense", "text", "category", "content_type", "sparse")


class FakeField:
    def __init__(self, name, datatype, **kwargs):
        self.name = name
        self.datatype = datatype
        self.params = dict(kwargs)


class FakeSchema:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.fields = []
        self.functions = []

    def add_field(self, field_name, datatype, **kwargs):
        self.fields.append(FakeField(field_name, datatype, **kwargs))
        return self

    def add_function(self, function):
        self.functions.append(function)
        return self


def _describe(dim=4, fields=V2_FIELDS):
    return {
        "fields": [
            {"name": name, "params": {"dim": dim} if name == "dense" else {}}
            for name in fields
        ]
    }


class FakeMilvus:
    def __init__(self, *, exists=False, dim=4, fields=V2_FIELDS, hits=()):
        self.exists = exists
        self.dim = dim
        self.fields = fields
        self.hits = list(hits)
        self.created = []
        self.upserted = []
        self.searched = []
        self.hybrid = []
        self.deleted = []
        self.dropped = []
        self.closed = False

    async def has_collection(self, collection_name=None):
        return self.exists

    def create_schema(self, **kwargs):
        return FakeSchema(**kwargs)

    async def create_collection(self, **kwargs):
        self.created.append(kwargs)
        self.exists = True

    async def describe_collection(self, collection_name=None):
        return _describe(self.dim, self.fields)

    async def upsert(self, collection_name=None, data=None):
        self.upserted.append(data)

    async def search(self, collection_name=None, **kwargs):
        self.searched.append(kwargs)
        return [self.hits]

    async def hybrid_search(self, collection_name=None, **kwargs):
        self.hybrid.append(kwargs)
        return [self.hits]

    async def delete(self, collection_name=None, ids=None):
        self.deleted.append(list(ids))

    async def drop_collection(self, collection_name=None):
        self.dropped.append(collection_name)
        self.exists = False

    async def close(self):
        self.closed = True


def _store(fake, *, dim=4, collection="knowledge"):
    return MilvusVectorStore(
        uri="http://x:19530", collection=collection, dim=dim, client=fake
    )


def _doc(chunk_id=1, *, text="分类\n问法\n答案", category="测试", content_type="faq"):
    return VectorDocument(
        id=chunk_id,
        vector=[1.0, 0.0, 0.0, 0.0],
        text=text,
        category=category,
        content_type=content_type,
    )


@pytest.mark.asyncio
async def test_ensure_collection_creates_schema_v2():
    fake = FakeMilvus(exists=False)
    store = _store(fake, dim=4)
    await store.ensure_collection()

    created = fake.created[0]
    assert created["collection_name"] == "knowledge"
    assert created["consistency_level"] == "Strong"
    assert created["schema"].kwargs == {"auto_id": False, "enable_dynamic_field": False}
    # 不再走 fast path：不接受 dimension / vector_field_name 这类旧参数。
    assert "dimension" not in created
    assert "vector_field_name" not in created


@pytest.mark.asyncio
async def test_schema_has_six_fields_and_bm25_function():
    fake = FakeMilvus(exists=False)
    store = _store(fake, dim=4)
    await store.ensure_collection()

    schema = fake.created[0]["schema"]
    assert {field.name for field in schema.fields} == set(V2_FIELDS)

    dense = next(field for field in schema.fields if field.name == "dense")
    assert dense.params["dim"] == 4

    text = next(field for field in schema.fields if field.name == "text")
    assert text.params["max_length"] == 65535
    assert text.params["enable_analyzer"] is True
    assert text.params["analyzer_params"] == {"type": "chinese"}

    # pymilvus 3.0.2 的 schema.functions 是 Function 对象列表
    # （`to_dict()` 才是 dict），属性名与构造参数一致。
    function = schema.functions[0]
    assert function.name == "text_bm25"
    assert function.type == 1  # FunctionType.BM25
    assert function.input_field_names == ["text"]
    assert function.output_field_names == ["sparse"]


@pytest.mark.asyncio
async def test_index_params_dense_and_sparse():
    fake = FakeMilvus(exists=False)
    store = _store(fake, dim=4)
    await store.ensure_collection()

    index_params = fake.created[0]["index_params"]
    by_field = {param.field_name: param.to_dict() for param in index_params}
    assert by_field["dense"]["index_type"] == "AUTOINDEX"
    assert by_field["dense"]["metric_type"] == "COSINE"
    assert by_field["sparse"]["index_type"] == "SPARSE_INVERTED_INDEX"
    assert by_field["sparse"]["metric_type"] == "BM25"


@pytest.mark.asyncio
async def test_existing_collection_missing_field_raises_config_error():
    fake = FakeMilvus(exists=True, fields=("id", "dense", "category", "content_type"))
    store = _store(fake, dim=4)
    with pytest.raises(RagConfigError) as excinfo:
        await store.ensure_collection()

    message = str(excinfo.value)
    assert "--reset" in message
    assert "text" in message and "sparse" in message
    assert fake.created == []


@pytest.mark.asyncio
async def test_existing_collection_wrong_dim_raises_config_error():
    fake = FakeMilvus(exists=True, dim=8)
    store = _store(fake, dim=4)
    with pytest.raises(RagConfigError) as excinfo:
        await store.ensure_collection()
    assert "--reset" in str(excinfo.value)


@pytest.mark.asyncio
async def test_upsert_shape_includes_text_and_metadata():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    await store.upsert(
        [
            _doc(1, text="分类A\n问法A\n答案A", category="分类A", content_type="policy"),
            _doc(2, text="分类B\n问法B\n答案B", category="分类B"),
        ]
    )

    assert fake.upserted[0] == [
        {
            "id": 1,
            "dense": [1.0, 0.0, 0.0, 0.0],
            "text": "分类A\n问法A\n答案A",
            "category": "分类A",
            "content_type": "policy",
        },
        {
            "id": 2,
            "dense": [1.0, 0.0, 0.0, 0.0],
            "text": "分类B\n问法B\n答案B",
            "category": "分类B",
            "content_type": "faq",
        },
    ]
    # sparse 由服务端 BM25 Function 生成，客户端绝不写。
    assert all("sparse" not in row for row in fake.upserted[0])


@pytest.mark.asyncio
async def test_upsert_none_content_type_becomes_empty_string():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    await store.upsert([_doc(1, content_type=None)])
    assert fake.upserted[0][0]["content_type"] == ""


@pytest.mark.asyncio
async def test_upsert_rejects_text_over_65535_utf8_bytes():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    long_text = "中" * 21846  # 3 字节/字 → 65538 字节，越界
    with pytest.raises(ValueError) as excinfo:
        await store.upsert([_doc(7, text=long_text)])

    assert "7" in str(excinfo.value)
    assert fake.upserted == []


@pytest.mark.asyncio
async def test_upsert_empty_is_noop():
    fake = FakeMilvus(exists=True)
    store = _store(fake)
    await store.upsert([])
    assert fake.upserted == []


@pytest.mark.asyncio
async def test_dense_search_uses_filter_and_strong():
    fake = FakeMilvus(
        exists=True,
        hits=[{"id": 2, "distance": 0.5}, {"id": 1, "distance": 0.9}],
    )
    store = _store(fake)
    expr = 'category == "配送与运费"'
    hits = await store.search([0.1, 0.2, 0.3, 0.4], limit=3, expr=expr)

    kwargs = fake.searched[0]
    assert kwargs["data"] == [[0.1, 0.2, 0.3, 0.4]]
    assert kwargs["anns_field"] == "dense"
    assert kwargs["search_params"] == {"metric_type": "COSINE"}
    assert kwargs["limit"] == 3
    assert kwargs["filter"] == expr
    assert kwargs["consistency_level"] == "Strong"
    assert hits == [VectorHit(id=1, score=0.9), VectorHit(id=2, score=0.5)]


@pytest.mark.asyncio
async def test_bm25_search_uses_sparse_and_query_text():
    fake = FakeMilvus(exists=True, hits=[{"id": 1, "distance": 2.5}])
    store = _store(fake)
    hits = await store.bm25_search(
        "F30 电池", limit=5, expr='content_type == "faq"'
    )

    kwargs = fake.searched[0]
    assert kwargs["data"] == ["F30 电池"]
    assert kwargs["anns_field"] == "sparse"
    assert kwargs["search_params"] == {"metric_type": "BM25"}
    assert kwargs["limit"] == 5
    assert kwargs["filter"] == 'content_type == "faq"'
    assert kwargs["consistency_level"] == "Strong"
    assert hits == [VectorHit(id=1, score=2.5)]


@pytest.mark.asyncio
async def test_hybrid_search_builds_two_requests_and_rrf():
    fake = FakeMilvus(exists=True, hits=[{"id": 3, "distance": 0.032}])
    store = _store(fake)
    expr = 'category == "型号与参数"'
    hits = await store.hybrid_search(
        [1.0, 0.0, 0.0, 0.0], "F30 电池", limit=4, rrf_k=7, expr=expr
    )

    kwargs = fake.hybrid[0]
    assert kwargs["limit"] == 4
    assert kwargs["consistency_level"] == "Strong"
    assert kwargs["output_fields"] == ["id"]
    assert len(kwargs["reqs"]) == 2

    dense, sparse = kwargs["reqs"]
    assert dense.anns_field == "dense"
    assert dense.param == {"metric_type": "COSINE"}
    assert sparse.anns_field == "sparse"
    assert sparse.param == {"metric_type": "BM25"}
    # filter 只走每个子请求的 expr（hybrid_search 没有顶层 filter 参数）。
    assert dense.expr == expr
    assert sparse.expr == expr
    assert dense.limit == 4 and sparse.limit == 4
    assert sparse.data == ["F30 电池"]
    assert kwargs["ranker"].dict() == {"strategy": "rrf", "params": {"k": 7}}
    assert hits == [VectorHit(id=3, score=0.032)]


@pytest.mark.asyncio
async def test_search_missing_collection_raises_not_ready():
    fake = FakeMilvus(exists=False)
    store = _store(fake)
    with pytest.raises(RagNotReadyError):
        await store.search([1.0, 0.0, 0.0, 0.0], limit=3)
    assert fake.created == []


@pytest.mark.asyncio
async def test_milvus_call_failure_wraps_unavailable():
    fake = FakeMilvus(exists=True)
    store = _store(fake)

    async def boom(name, data):
        raise RuntimeError("connection reset")

    fake.upsert = boom
    with pytest.raises(MilvusUnavailableError):
        await store.upsert([_doc(1)])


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
