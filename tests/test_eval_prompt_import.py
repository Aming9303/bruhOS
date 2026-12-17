import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.eval import load_prompts, run_eval


def test_empty_expect_does_not_pass_vacuously():
    with pytest.raises(ValueError, match="expect"):
        run_eval(RulesPlanner, prompts=[{"text": "Fly to the moon.", "expect": []}])


def test_bare_string_expect_is_rejected_not_iterated_by_character():
    with pytest.raises(ValueError, match="expect"):
        run_eval(RulesPlanner, prompts=[{"text": "Stop.", "expect": "success"}])


def test_malformed_prompt_set_fails_before_any_prompt_runs(tmp_path):
    path = tmp_path / "prompts.toml"
    path.write_text('[[prompt]]\ntext = "Stop."\nexpect = ["success"]\n\n'
                    '[[prompt]]\ntext = "Wave."\n')
    with pytest.raises(ValueError, match="prompt 1"):
        load_prompts(path)


@pytest.mark.parametrize("content", ["[other]\nx = 1\n", "prompt = []\n"])
def test_missing_prompt_table_is_a_clear_error(tmp_path, content):
    path = tmp_path / "prompts.toml"
    path.write_text(content)
    with pytest.raises(ValueError, match=r"\[\[prompt\]\]"):
        load_prompts(path)


def test_explicit_empty_selection_does_not_load_defaults():
    assert run_eval(RulesPlanner, prompts=[]).results == []


def test_shipped_prompt_set_still_loads():
    assert len(load_prompts()) == 20
