from agent_memory.agent import SupportAgent
from agent_memory.llm import ScriptedLLM

from .conftest import TENANT, USER


def build_agent(store):
    return SupportAgent(store, ScriptedLLM(), tenant=TENANT, user=USER)


def test_end_to_end_memory_story(store, clock):
    agent = build_agent(store)

    first = agent.chat(
        "s1",
        "我叫林舟，现在住在上海，我的会员等级是黄金。我更喜欢用邮件联系。",
    )
    assert first.answer == "好的，我记下了。"
    assert {result.action for result in first.writes} == {"created"}
    assert len(first.writes) == 4

    second = agent.chat("s1", "我的邮箱是 linzhou@example.com")
    assert len(second.writes) == 1

    answer = agent.chat("s1", "我叫什么？现在住在哪里？会员等级是什么？")
    assert "林舟" in answer.answer
    assert "上海" in answer.answer
    assert "黄金" in answer.answer
    assert answer.citation_check["unknown"] == []
    assert len(answer.citation_check["cited"]) == 3

    clock.advance(days=12)
    moved = agent.chat("s2", "我上个月搬到成都了，现在住在成都。")
    assert moved.writes[0].action == "superseded"
    assert moved.writes[0].memory.version == 2

    after = agent.chat("s2", "我现在住在哪里？")
    assert "成都" in after.answer
    assert "上海" not in after.answer

    forgotten = agent.chat("s3", "请忘记我的邮箱。")
    assert forgotten.forgotten == 1
    assert "删除" in forgotten.answer

    missing = agent.chat("s3", "我的邮箱是什么？")
    assert "没有" in missing.answer
    assert missing.citation_check["unknown"] == []


def test_statement_does_not_trigger_citation_warnings(store):
    agent = build_agent(store)
    turn = agent.chat("s1", "记住：我对花生过敏")
    assert turn.answer == "好的，我记下了。"
    assert turn.citation_check["unknown"] == []


def test_forget_unknown_key_does_not_crash(store):
    agent = build_agent(store)
    turn = agent.chat("s1", "请忘记我的手机号。")
    assert turn.forgotten == 0
    assert turn.answer.startswith("好的")
