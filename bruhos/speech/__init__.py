"""English-first speech. ASR language, TTS voice and planner prompts default to English."""

from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass

DEFAULT_LANGUAGE = "en"


@dataclass
class SpeechConfig:
    language: str = DEFAULT_LANGUAGE
    asr_model: str = "base.en"          # faster-whisper English-only checkpoint
    tts_voice: str = "en-us"
    allow_non_english: bool = False

    def __post_init__(self) -> None:
        if self.language != "en" and not self.allow_non_english:
            raise ValueError(f"bruhOS is English-first; language={self.language!r} needs allow_non_english=True")
        if isinstance(self.tts_voice, str) and not self.allow_non_english:
            # The voice is the other half of the English-first gate: language="fr"
            # is refused above, so tts_voice="fr" must not slip a non-English
            # voice past it. Only code-form voices (fr, fr-fr, cmn, mb-fr1,
            # gmw/fr) are checked; named voices (default, klatt) pass through.
            voice = self.tts_voice.strip().lower()
            if "/" in voice:
                voice = voice.rsplit("/", 1)[1]
            if voice.startswith("mb-"):
                voice = voice[3:]
            primary = voice
            for sep in "-_+/: ":
                primary = primary.split(sep, 1)[0]
            primary = primary.rstrip("0123456789")
            # eSpeak NG uses "uk" for Ukrainian; British English uses "en-gb".
            if primary.isalpha() and 2 <= len(primary) <= 3 and primary not in ("en", "us", "gb"):
                raise ValueError(
                    f"bruhOS is English-first; tts_voice={self.tts_voice!r} needs allow_non_english=True"
                )


class ASR(ABC):
    @abstractmethod
    def transcribe(self, wav_path: str) -> str: ...


class TTS(ABC):
    @abstractmethod
    def say(self, text: str) -> None: ...


class WhisperASR(ASR):
    """faster-whisper on CPU (int8). ``base.en`` runs on a Raspberry Pi 5 for short commands."""

    def __init__(self, cfg: SpeechConfig | None = None):
        from faster_whisper import WhisperModel  # optional extra: pip install bruhos[speech]
        self.cfg = cfg or SpeechConfig()
        self.model = WhisperModel(self.cfg.asr_model, device="cpu", compute_type="int8")

    def transcribe(self, wav_path: str) -> str:
        segments, _ = self.model.transcribe(wav_path, language=self.cfg.language, beam_size=1, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()


class EspeakTTS(TTS):
    def __init__(self, cfg: SpeechConfig | None = None):
        self.cfg = cfg or SpeechConfig()
        self.bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.bin:
            raise RuntimeError("espeak-ng not found (apt install espeak-ng)")

    def say(self, text: str) -> None:
        # Text goes in on stdin: as an argument, text starting with "-" is parsed as an option (e.g. -w <file>).
        subprocess.run([self.bin, "-v", self.cfg.tts_voice, "--stdin"], input=text.encode(), check=False)


class PrintTTS(TTS):
    def say(self, text: str) -> None:
        print(f"[bruh] {text}")
