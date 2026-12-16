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


def test_non_english_with_english_only_asr_model_is_refused():
    # allow_non_english alone must not keep the default base.en checkpoint:
    # an English-only model cannot transcribe the configured language.
    with pytest.raises(ValueError, match="English-only"):
        SpeechConfig(language="zh", allow_non_english=True)
    with pytest.raises(ValueError, match="English-only"):
        SpeechConfig(language="zh", allow_non_english=True, asr_model="models/small.en")


@pytest.mark.parametrize("path", ["C:\\models\\small.en\\", "models/small.en/.", r"models\small.en"])
def test_english_only_directory_uses_checkpoint_name(path):
    with pytest.raises(ValueError, match="English-only") as error:
        SpeechConfig(language="zh", allow_non_english=True, asr_model=path)
    assert "(e.g. 'small')" in str(error.value)
    assert SpeechConfig(asr_model=path).asr_model == path


def test_multilingual_directory_under_english_named_parent():
    path = "C:\\models.en\\small\\"
    assert SpeechConfig(language="zh", allow_non_english=True, asr_model=path).asr_model == path


def test_non_english_with_multilingual_asr_model_is_allowed():
    cfg = SpeechConfig(language="zh", allow_non_english=True, asr_model="base")
    assert cfg.asr_model == "base"
    assert SpeechConfig().asr_model == "base.en"   # English default unchanged


@pytest.mark.parametrize("cfg", sorted((ROOT / "configs").glob("*.toml")))
def test_shipped_configs_are_english(cfg):
    with open(cfg, "rb") as f:
        speech = tomllib.load(f)["speech"]
    SpeechConfig(**speech)
    assert speech["language"] == "en"
