import math

from agent_memory.textutil import (
    cosine,
    embed,
    estimate_tokens,
    fingerprint,
    fts_query,
    normalize_text,
    normalize_value,
    tokenize,
)


def test_normalize_text_collapses_whitespace_and_width():
    assert normalize_text("  我  住在\n上海  ") == "我 住在 上海"
    assert normalize_text("ＡＢＣ１２３") == "ABC123"


def test_normalize_value_strips_punctuation():
    assert normalize_value(" 华东区，。") == "华东区"
    assert normalize_value("GOLD") == "gold"


def test_tokenize_cjk_bigrams():
    assert tokenize("我喜欢咖啡") == ["我喜", "喜欢", "欢咖", "咖啡"]


def test_tokenize_mixed_language_drops_stopwords():
    tokens = tokenize("My favorite city is 上海")
    assert "my" not in tokens
    assert "favorite" in tokens
    assert "上海" in tokens


def test_fts_query_quotes_terms():
    query = fts_query("我住在上海")
    assert query is not None
    assert '"我住"' in query
    assert " OR " in query


def test_fts_query_empty_for_punctuation_only():
    assert fts_query("，。！？") is None


def test_fingerprint_is_stable_and_normalised():
    one = fingerprint("fact", "home_city", "上海")
    two = fingerprint("fact", "home_city", " 上海。")
    three = fingerprint("fact", "home_city", "成都")
    assert one == two
    assert one != three


def test_embedding_is_normalised():
    vector = embed("用户当前住在成都")
    assert math.isclose(sum(v * v for v in vector), 1.0, rel_tol=1e-6)
    assert cosine(vector, vector) > 0.999


def test_estimate_tokens_conservative_for_cjk():
    assert estimate_tokens("上海") == 2
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("") == 0
