import pytest

from pipeline.prompts import EXPANSIONS, expand_query


def test_building_triggers_expansion():
    prompts = expand_query("a building seen from orbit")
    assert prompts == EXPANSIONS["building"]
    assert 10 <= len(set(prompts)) <= 20


def test_unknown_query_is_preserved():
    assert expand_query("  A Bridge  ") == ["  A Bridge  "]


def test_case_insensitive_match():
    assert expand_query("Find BUILDINGS") == EXPANSIONS["building"]


@pytest.mark.parametrize("query", ["building", "bridge", ""])
def test_result_is_list_of_strings(query):
    prompts = expand_query(query)
    assert isinstance(prompts, list)
    assert all(isinstance(prompt, str) for prompt in prompts)
