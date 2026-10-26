"""挖掘 Schema 与 Prompt 的接线。

Prompt 写得好不好测不了（和 `customer_service.py` 同理），这里只钉两件事：
默认值（没有可抽的问答时 `pairs` 必须是空列表，不能是 None）与
human 消息里确实带上了原文。system 里那两个哨兵是给 §8.4 的硬规则留的
回归位：删掉「通用」或「空 `pairs`」就说明有人重写了 Prompt，需要重跑
真实样本验收。
"""

from app.prompts.qa_mining import render_qa_mining_messages
from app.rag.schemas import QaExtraction, QaPair


def test_qa_schema_defaults():
    assert QaExtraction().pairs == []
    assert QaPair(question="q", answer="a").source_conversation_id is None


def test_render_qa_mining_messages_places_transcript_in_human_message():
    msgs = render_qa_mining_messages("[会话 1]\n用户：你好")
    assert msgs[-1].content == "[会话 1]\n用户：你好"
    assert "通用" in msgs[0].content
    assert "空 `pairs`" in msgs[0].content
