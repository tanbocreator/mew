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
    assert s.session_max_turns == 50


def test_settings_session_caps_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.max_sessions == 1000
    assert s.session_ttl_seconds == 3600
