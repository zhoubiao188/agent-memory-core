import pytest

from agent_memory.llm import OpenAICompatibleLLM, ScriptedLLM


def test_openai_client_parses_response_and_usage():
    captured = {}

    def transport(url, headers, payload):
        captured.update(url=url, headers=headers, payload=payload)
        return {
            "choices": [{"message": {"content": "你好"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        }

    llm = OpenAICompatibleLLM(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="demo",
        transport=transport,
    )
    response = llm.chat([{"role": "user", "content": "hi"}])
    assert response.content == "你好"
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 3
    assert captured["url"] == "https://example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["payload"]["model"] == "demo"


def test_openai_client_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = OpenAICompatibleLLM(api_key="")
    with pytest.raises(RuntimeError):
        llm.chat([{"role": "user", "content": "hi"}])


def test_scripted_llm_answers_from_context_and_cites():
    context = (
        "以下是与当前问题相关的用户长期记忆（按相关度排序）。"
        "只使用与问题有关的内容；引用某条记忆时，在句末标注 [M:记忆ID]。\n"
        "- [M:abc123] (fact key=home_city; 更新于 2026-12-20; 置信度 0.90) 用户当前住在成都"
    )
    llm = ScriptedLLM()
    response = llm.chat(
        [
            {"role": "system", "content": "system"},
            {"role": "system", "content": context},
            {"role": "user", "content": "我现在住在哪里？"},
        ]
    )
    assert "成都" in response.content
    assert "[M:abc123]" in response.content


def test_scripted_llm_refuses_without_memory():
    llm = ScriptedLLM()
    response = llm.chat(
        [
            {"role": "system", "content": "system"},
            {"role": "system", "content": "（没有相关长期记忆）"},
            {"role": "user", "content": "我的邮箱是什么？"},
        ]
    )
    assert "没有" in response.content


def test_scripted_llm_answers_statements_blandly():
    llm = ScriptedLLM()
    response = llm.chat([{"role": "user", "content": "我搬到成都了。"}])
    assert response.content == "好的，我记下了。"
