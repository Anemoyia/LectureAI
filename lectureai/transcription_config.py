"""Typowana konfiguracja transkrypcji wspólna dla aplikacji i benchmarku ASR.

Pierwszeństwo w `TranscriptionConfig.resolve()`:
1. argumenty jawne (różne od None),
2. zmienne LECTUREAI_WHISPER_MODEL, LECTUREAI_DEVICE, LECTUREAI_COMPUTE_TYPE,
3. plik JSON wskazany przez LECTUREAI_TRANSCRIPTION_CONFIG,
4. wartości domyślne klasy.
"""
from dataclasses import asdict, dataclass, field, fields
import json
from math import isfinite
import os
from pathlib import Path

DEVICES = ("cpu", "cuda", "auto")
COMPUTE_TYPES = (
    "default", "auto", "int8", "int8_float32", "int8_float16", "int8_bfloat16",
    "int16", "float16", "bfloat16", "float32",
)
CONFIG_FILE_VARIABLE = "LECTUREAI_TRANSCRIPTION_CONFIG"
ENVIRONMENT = {
    "model": "LECTUREAI_WHISPER_MODEL",
    "device": "LECTUREAI_DEVICE",
    "compute_type": "LECTUREAI_COMPUTE_TYPE",
}


def _require(condition, message):
    if not condition:
        raise ValueError(f"Konfiguracja transkrypcji: {message}")


def _is_number(value):
    return type(value) in (int, float) and isfinite(value)


def _reject_unknown(data, cls, name):
    _require(isinstance(data, dict), f"{name} musi być obiektem")
    unknown = sorted(set(data) - {item.name for item in fields(cls)})
    _require(not unknown, f"nieznane pola {name}: {', '.join(unknown)}")


@dataclass(frozen=True)
class VadConfig:
    """Wybrane parametry Silero VAD. None pozostawia wartość faster-whisper."""

    threshold: float | None = None
    min_speech_duration_ms: int | None = None
    min_silence_duration_ms: int | None = None
    speech_pad_ms: int | None = None

    def __post_init__(self):
        _require(self.threshold is None or (_is_number(self.threshold) and 0 < self.threshold < 1),
                 "vad.threshold musi leżeć między 0 a 1")
        for name in ("min_speech_duration_ms", "min_silence_duration_ms", "speech_pad_ms"):
            value = getattr(self, name)
            _require(value is None or (type(value) is int and value >= 0),
                     f"vad.{name} musi być nieujemną liczbą całkowitą")

    def options(self):
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class TranscriptionConfig:
    model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 0  # 0 pozostawia wybór bibliotece
    language: str = "pl"
    beam_size: int = 5
    vad_filter: bool = True
    vad: VadConfig = field(default_factory=VadConfig)
    condition_on_previous_text: bool = True
    initial_prompt: str | None = None
    word_timestamps: bool = False

    def __post_init__(self):
        if isinstance(self.model, Path):
            object.__setattr__(self, "model", str(self.model))
        _require(isinstance(self.model, str) and self.model.strip(), "model musi być nazwą lub ścieżką")
        _require(self.device in DEVICES, f"device musi być jednym z: {', '.join(DEVICES)}")
        _require(self.compute_type in COMPUTE_TYPES,
                 f"compute_type musi być jednym z: {', '.join(COMPUTE_TYPES)}")
        _require(type(self.cpu_threads) is int and self.cpu_threads >= 0,
                 "cpu_threads musi być nieujemną liczbą całkowitą")
        _require(isinstance(self.language, str) and self.language.isalpha() and self.language.islower(),
                 "language musi być kodem języka, np. pl")
        _require(type(self.beam_size) is int and self.beam_size >= 1,
                 "beam_size musi być dodatnią liczbą całkowitą")
        for name in ("vad_filter", "condition_on_previous_text", "word_timestamps"):
            _require(type(getattr(self, name)) is bool, f"{name} musi być wartością true lub false")
        _require(isinstance(self.vad, VadConfig), "vad musi być obiektem VadConfig")
        _require(self.initial_prompt is None
                 or (isinstance(self.initial_prompt, str) and self.initial_prompt.strip()),
                 "initial_prompt musi być niepustym tekstem albo null")

    @classmethod
    def from_dict(cls, data):
        _reject_unknown(data, cls, "konfiguracji")
        data = dict(data)
        if "vad" in data and not isinstance(data["vad"], VadConfig):
            _reject_unknown(data["vad"], VadConfig, "vad")
            data["vad"] = VadConfig(**data["vad"])
        return cls(**data)

    @classmethod
    def resolve(cls, **overrides):
        """Łączy źródła konfiguracji zgodnie z pierwszeństwem opisanym w module."""
        values = {}
        if path := os.getenv(CONFIG_FILE_VARIABLE):
            try:
                values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as error:
                raise ValueError(f"Nie można wczytać {CONFIG_FILE_VARIABLE}: {error}") from error
            _reject_unknown(values, cls, "konfiguracji")
        for name, variable in ENVIRONMENT.items():
            if value := os.getenv(variable):
                values[name] = value
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls.from_dict(values)

    def to_dict(self):
        return asdict(self)

    def inference_options(self):
        """Argumenty przekazywane do WhisperModel.transcribe()."""
        options = {
            "language": self.language,
            "beam_size": self.beam_size,
            "vad_filter": self.vad_filter,
            "condition_on_previous_text": self.condition_on_previous_text,
            "initial_prompt": self.initial_prompt,
            "word_timestamps": self.word_timestamps,
        }
        vad_options = self.vad.options()
        if self.vad_filter and vad_options:
            options["vad_parameters"] = vad_options
        return options
