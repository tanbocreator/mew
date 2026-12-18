"""模型工厂的单元测试：只验配置装配与缺失校验，不真打上游。

真打上游的验证在 scripts/smoke_llm.py，那是人跑的冒烟脚本，不是单测。
"""

import pytest
from langchain_openai import ChatOpenAI

from app.config import Settings
from app.llm import get_chat_model


def _settings(**overrides) -> Settings:
    """构造一份与真实 .env 隔离的配置，避免本机 .env 串味。"""
    base = {
        "_env_file": None,
        "llm_base_url": "http://upstream.test/v1",
        "llm_api_key": "sk-unit-test",
        "llm_model": "unit-test-model",
        "llm_extra_body": "",
    }
    base.update(overrides)
    return Settings(**base)


def test_get_chat_model_assembles_from_settings(monkeypatch):
    monkeypatch.setattr("app.llm.settings", _settings(llm_temperature=0.7))

    model = get_chat_model()

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "unit-test-model"
    assert model.openai_api_base == "http://upstream.test/v1"
    assert model.temperature == 0.7
    assert model.openai_api_key.get_secret_value() == "sk-unit-test"


def test_get_chat_model_uses_model_override(monkeypatch):
    monkeypatch.setattr("app.llm.settings", _settings())

    model = get_chat_model("intent-small")

    assert model.model_name == "intent-small"
    assert model.openai_api_base == "http://upstream.test/v1"


def test_get_chat_model_omits_extra_body_when_blank(monkeypatch):
    """留空 = 发纯 OpenAI 协议的请求。这是「换 .env 即可换上游」的前提：
    默认请求体里不能带上任何厂商私有字段。"""
    monkeypatch.setattr("app.llm.settings", _settings(llm_extra_body=""))

    assert get_chat_model().extra_body is None


def test_get_chat_model_passes_extra_body_when_set(monkeypatch):
    """厂商私有参数的逃生口。DeepSeek V4 靠它关 thinking（实测首 token 5.0s → 1.1s）。"""
    monkeypatch.setattr(
        "app.llm.settings",
        _settings(llm_extra_body='{"thinking": {"type": "disabled"}}'),
    )

    assert get_chat_model().extra_body == {"thinking": {"type": "disabled"}}


@pytest.mark.parametrize("bad", ["{not json", '["thinking"]', '"text"'])
def test_get_chat_model_rejects_unusable_extra_body(monkeypatch, bad):
    """非 JSON、或不是 JSON 对象的，要在这里炸并指出变量名——
    否则会一路带到上游变成看不懂的 400。"""
    monkeypatch.setattr("app.llm.settings", _settings(llm_extra_body=bad))

    with pytest.raises(RuntimeError, match="LLM_EXTRA_BODY"):
        get_chat_model()


@pytest.mark.parametrize(
    ("field", "env_var"),
    [
        ("llm_base_url", "LLM_BASE_URL"),
        ("llm_api_key", "LLM_API_KEY"),
        ("llm_model", "LLM_MODEL"),
    ],
)
def test_get_chat_model_names_the_missing_env_var(monkeypatch, field, env_var):
    """配置缺失必须在这里炸，且错误信息直指缺哪个变量。

    这是 Task 1 的裁决：Settings 字段默认空串（保证 import 安全），
    非空校验下移到本函数——所以这个测试是那道校验的唯一守卫。
    """
    monkeypatch.setattr("app.llm.settings", _settings(**{field: ""}))

    with pytest.raises(RuntimeError, match=env_var):
        get_chat_model()


def test_get_chat_model_enables_stream_usage(monkeypatch):
    """流式生成要在 Langfuse trace 里带 token usage，必须开 stream_usage。"""
    monkeypatch.setattr("app.llm.settings", _settings())

    model = get_chat_model()

    assert model.stream_usage is True
