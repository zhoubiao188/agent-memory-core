from agent_memory.extract import LLMExtractor, RuleExtractor
from agent_memory.llm import LLMResponse


class FakeLLM:
    def __init__(self, content: str) -> None:
        self.content = content

    def chat(self, messages, temperature=0.0, max_tokens=800):
        return LLMResponse(self.content)


def test_extracts_facts_from_normalised_text():
    extractor = RuleExtractor()
    candidates = extractor.extract(
        "我叫林舟，现在住在上海，我的会员等级是黄金。我更喜欢用邮件联系。"
    )
    by_key = {c.key: c for c in candidates}
    assert by_key["display_name"].value == "林舟"
    assert by_key["home_city"].value == "上海"
    assert by_key["membership_tier"].value == "黄金"
    assert any(c.type.value == "preference" for c in candidates)


def test_extracts_city_after_nfkc_punctuation_change():
    # NFKC turns the full-width comma into ",", which used to break the regex.
    candidates = RuleExtractor().extract("现在住在上海,我的会员等级是黄金。")
    assert {c.key for c in candidates} >= {"home_city", "membership_tier"}


def test_email_and_move_statement():
    extractor = RuleExtractor()
    email = extractor.extract("我的邮箱是 linzhou@example.com")
    assert any(c.key == "email" and c.value == "linzhou@example.com" for c in email)

    moved = extractor.extract("我上个月搬到成都了，现在住在成都。")
    assert [c.value for c in moved if c.key == "home_city"] == ["成都"]


def test_ignores_questions_and_forget_requests():
    extractor = RuleExtractor()
    assert extractor.extract("我住在上海吗？") == []
    assert extractor.extract("请忘记我的邮箱。") == []


def test_explicit_remember():
    candidates = RuleExtractor().extract("记住：合同到期日是 2027-03-01")
    assert len(candidates) == 1
    assert candidates[0].content == "合同到期日是 2027-03-01"
    assert candidates[0].importance >= 0.7


def test_llm_extractor_parses_fenced_json():
    raw = """```json
    [{"type": "fact", "key": "home_city", "value": "成都",
      "content": "用户当前住在成都", "confidence": 1.7, "importance": 0.8}]
    ```"""
    candidates = LLMExtractor(FakeLLM(raw)).extract("我搬到成都了", "s1", "m1")
    assert len(candidates) == 1
    assert candidates[0].type.value == "fact"
    assert candidates[0].confidence == 1.0
    assert candidates[0].source_session == "s1"


def test_llm_extractor_rejects_invalid_json_and_unknown_types():
    assert LLMExtractor(FakeLLM("not json")).extract("x") == []
    raw = '[{"type": "guess", "content": "x"}, {"type": "fact", "content": ""}]'
    assert LLMExtractor(FakeLLM(raw)).extract("x") == []
