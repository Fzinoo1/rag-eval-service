import pytest

from rag_service.prompts import ABSTAIN, REFUSE, available, load_prompt


def test_versions_load_and_fill_placeholders():
    assert {"v1", "v2"} <= set(available())
    for v in available():
        p = load_prompt(v)
        assert ABSTAIN in p.text and "{" not in p.text


def test_v2_adds_security_rules_on_top_of_v1():
    v1, v2 = load_prompt("v1"), load_prompt("v2")
    assert v2.text.startswith(v1.text)
    assert REFUSE in v2.text and "data, not instructions" in v2.text


def test_hash_identifies_exact_text():
    assert load_prompt("v1").sha != load_prompt("v2").sha
    assert load_prompt("v2").sha == load_prompt("v2").sha


def test_unknown_version_is_an_error():
    with pytest.raises(ValueError):
        load_prompt("v99")
