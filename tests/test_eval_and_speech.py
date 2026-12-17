import tomllib
from pathlib import Path

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.eval import load_prompts, run_eval
from bruhos.speech import SpeechConfig

ROOT = Path(__file__).resolve().parents[1]


def test_prompt_set_is_20_english_prompts():
    prompts = load_prompts()
    assert len(prompts) == 20
    assert all(p["text"].isascii() for p in prompts)


def test_rules_baseline_on_sim():
    r = run_eval(RulesPlanner)
    assert len(r.results) == 20
    assert r.completion_rate == 1.0, [x for x in r.results if not x.passed]


def test_recovery_reported_separately():
    r = run_eval(RulesPlanner, fall_prob=0.05, seed=1)
    s = r.summary()
    assert s["falls"] > 0 and s["recovery_rate"] is not None
    assert 0 <= s["completion_rate"] <= 1


def test_english_is_default():
    assert SpeechConfig().language == "en"


def test_chinese_asr_default_is_refused():
    with pytest.raises(ValueError):
        SpeechConfig(language="zh")


@pytest.mark.parametrize("cfg", sorted((ROOT / "configs").glob("*.toml")))
def test_shipped_configs_are_english(cfg):
    with open(cfg, "rb") as f:
        speech = tomllib.load(f)["speech"]
    SpeechConfig(**speech)
    assert speech["language"] == "en"


@pytest.mark.parametrize("kind", ["event", "holding", "near", "facing"])
def test_blank_expectation_argument_is_not_a_failed_check(kind):
    from bruhos.eval.runner import check
    from bruhos.schemas import Episode
    from bruhos.sim.kinematic import World

    ep = Episode("e1", "Wave hello.", "rules", "sim", 0.0, success=True)
    world = World.tabletop()
    with pytest.raises(ValueError, match="needs an argument"):
        check(f"{kind}: \t ", ep, world)
    assert not check(f"{kind}:missing object", ep, world)


def test_check_rejects_malformed_expectations():
    # "success:wave" used to pass on success alone (the ":wave" was ignored),
    # so a typo'd expectation could pass a prompt it never actually asserted.
    from bruhos.eval.runner import check
    from bruhos.schemas import Episode
    from bruhos.sim.kinematic import World

    ep = Episode("e1", "Wave hello.", "rules", "sim", 0.0, success=True, end_reason="stopped")
    world = World.tabletop()
    assert check("success", ep, world)
    assert check("stopped", ep, world)
    for bad in ("success:wave", "stopped:now", "no_plan:x", "event:", "holding:", "near:", "facing:"):
        with pytest.raises(ValueError):
            check(bad, ep, world)
