import tomllib
from pathlib import Path
from types import SimpleNamespace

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


def test_brain_factory_failure_fails_one_prompt_not_the_whole_eval():
    """make_brain() used to sit unguarded in the per-prompt loop (plus one extra
    call after it just to name the report), so a factory that raised on one
    prompt aborted the eval: later prompts never ran and no report came back.
    A construction failure is that prompt's failure, like a plan() failure is
    its episode's."""
    calls = {"n": 0}

    def flaky_factory():
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return RulesPlanner()

    prompts = [{"text": "Wave hello.", "expect": ["event:wave"]},
               {"text": "Stop.", "expect": ["stopped"]},
               {"text": "Wave hello.", "expect": ["event:wave"]}]
    r = run_eval(flaky_factory, prompts=prompts)
    assert [x.passed for x in r.results] == [True, False, True]
    assert r.results[1].failed_checks == ["stopped"]
    assert "brain factory error: boom" in r.results[1].end_reason
    assert r.brain == "rules"
    assert calls["n"] == 3  # one construction per prompt, no extra for the name


@pytest.mark.parametrize("invalid", [None, SimpleNamespace(name="incomplete")])
def test_invalid_factory_result_does_not_discard_other_prompts(invalid):
    brains = iter([RulesPlanner(), invalid, RulesPlanner()])
    wave = {"text": "Wave hello.", "expect": ["event:wave"]}
    fallen = {"text": "Stop.", "expect": ["stopped"], "world": {"fallen": True}}
    report = run_eval(lambda: next(brains), prompts=[wave, fallen, wave])
    assert [r.passed for r in report.results] == [True, False, True]
    failure = report.results[1]
    assert failure.end_reason.startswith("brain factory error:")
    assert failure.failed_checks == ["stopped"]
    assert failure.falls == 1
    assert report.brain == "rules"
