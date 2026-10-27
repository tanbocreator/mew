from app.config import Settings


def test_settings_reads_from_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    s = Settings(_env_file=None)

    assert s.llm_base_url == "http://example.test/v1"
    assert s.llm_api_key == "sk-test"
    assert s.llm_model == "test-model"


def test_settings_context_defaults():
    """_env_file=None 让本测试与实际 .env 隔离，否则 Task 2 建出 .env 后会串味。"""
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")

    assert s.llm_temperature == 0.3
    assert s.context_token_budget == 4000
    assert s.min_keep_turns == 2


def test_settings_session_caps_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.max_sessions == 1000
    assert s.session_ttl_seconds == 3600


def test_rag_settings_defaults():
    s = Settings(
        _env_file=None,
        llm_base_url="http://x",
        llm_api_key="k",
        llm_model="m",
    )
    expected = {
        "embed_batch_size": 16,
        "embed_timeout_seconds": 30,
        "embed_warmup": True,
        "embed_warmup_timeout_seconds": 60,
        "milvus_uri": "http://192.168.172.130:19530",
        "milvus_token": "",
        "milvus_collection": "knowledge",
        "milvus_consistency_level": "Strong",
        "rag_top_k": 3,
        "rag_score_threshold": 0.4,
        "rag_judge_accept_score": 0.8,
        "rag_judge_reject_score": 0.5,
        "rag_judge_timeout_seconds": 3,
        "knowledge_dir": "knowledge",
        "chunk_max_chars": 500,
        "chunk_overlap_chars": 80,
        "qa_dedup_threshold": 0.95,
        "qa_mining_batch_size": 8,
        "qa_mining_conversation_limit": 200,
        "qa_transcript_max_chars": 4000,
    }
    for name, value in expected.items():
        assert getattr(s, name) == value, name
