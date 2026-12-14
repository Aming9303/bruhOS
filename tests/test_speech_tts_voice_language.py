"""English-first gate must cover the TTS voice, not just the ASR language."""

import pytest

from bruhos.speech import SpeechConfig


@pytest.mark.parametrize("voice", ["fr", "fr-fr", "cmn", "de+f2", "mb-fr1", "gmw/fr"])
def test_non_english_tts_voice_needs_allow_non_english(voice):
    with pytest.raises(ValueError, match="tts_voice"):
        SpeechConfig(tts_voice=voice)


@pytest.mark.parametrize(
    "voice",
    ["en", "en-us", "en-gb-x-rp", "en-us+f3", "mb-en1", "default", "gmw/en"],
)
def test_english_tts_voice_is_accepted(voice):
    assert SpeechConfig(tts_voice=voice).tts_voice == voice


def test_non_english_tts_voice_with_opt_in_is_accepted():
    cfg = SpeechConfig(language="fr", tts_voice="fr-fr", allow_non_english=True)
    assert cfg.tts_voice == "fr-fr"
