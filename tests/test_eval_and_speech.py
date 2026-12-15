import tomllib
from pathlib import Path

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.eval import load_prompts, run_eval
from bruhos import speech
from bruhos.speech import EspeakTTS, SpeechConfig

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


def _espeak(monkeypatch, returncode):
    monkeypatch.setattr(speech.shutil, "which", lambda name: "/usr/bin/espeak-ng")
    seen = {}

    def fake_run(argv, input=None, check=False):
        seen["argv"] = argv
        return speech.subprocess.CompletedProcess(argv, returncode)

    monkeypatch.setattr(speech.subprocess, "run", fake_run)
    return EspeakTTS(), seen


def test_espeak_failure_is_not_silent(monkeypatch):
    # A mistyped tts_voice makes espeak exit non-zero; say() must surface that
    # instead of returning as if the robot had spoken.
    tts, _seen = _espeak(monkeypatch, returncode=1)
    with pytest.raises(RuntimeError, match="nothing was spoken"):
        tts.say("hello")


def test_espeak_success_still_speaks(monkeypatch):
    tts, seen = _espeak(monkeypatch, returncode=0)
    tts.say("hello")
    assert seen["argv"][1:] == ["-v", "en-us", "--stdin"]
