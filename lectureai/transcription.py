from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
from lectureai.transcript_search import validate_segments
from lectureai.transcription_config import TranscriptionConfig
from pathlib import Path
from tempfile import NamedTemporaryFile
from faster_whisper import WhisperModel


logger = logging.getLogger(__name__)

# Wartość 1.0 jest zarezerwowana dla zakończonego zapisu.
MAX_PROGRESS_BEFORE_SAVE = 0.99


class TranscriptionError(RuntimeError):
    """Silnik ASR nie przetworzył nagrania."""


@dataclass(frozen=True)
class TranscriptionResult:
    segments: list
    duration: float
    duration_after_vad: float | None = None

    @property
    def text(self):
        return " ".join(segment["text"] for segment in self.segments)


def load_whisper_model(model_size=None, device=None, compute_type=None, *, config=None):
    """Ładuje model. Argumenty jawne zastępują odpowiednie pola `config`."""
    explicit = {"model": model_size or None, "device": device or None, "compute_type": compute_type or None}
    if config is None:
        config = TranscriptionConfig.resolve(**explicit)
    else:
        config = TranscriptionConfig.from_dict(
            {**config.to_dict(), **{key: value for key, value in explicit.items() if value is not None}}
        )
    return WhisperModel(
        config.model,
        device=config.device,
        compute_type=config.compute_type,
        cpu_threads=config.cpu_threads,
    )


@contextmanager
def _engine_errors(audio_path):
    try:
        yield
    except Exception as error:
        raise TranscriptionError(
            f"Nie udało się przetworzyć pliku audio {Path(audio_path).name}: "
            f"{type(error).__name__}: {error}"
        ) from error


def run_transcription(model, audio_path, config, progress_callback=None):
    """Wykonuje pełną inferencję w pamięci. Pusta lista segmentów jest poprawnym wynikiem.

    faster-whisper zwraca segmenty leniwie, więc praca kończy się dopiero po przejściu generatora.
    """
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku audio: {audio_path}")

    with _engine_errors(audio_path):
        segments, info = model.transcribe(str(audio_path), **config.inference_options())
        iterator = iter(segments)

    duration = info.duration or 0.0
    transcript = []
    progress = 0.0
    while True:
        with _engine_errors(audio_path):
            segment = next(iterator, None)
        if segment is None:
            break
        text = segment.text.strip()
        if text:
            # word_timestamps może zwracać typy NumPy, których nie przyjmuje walidacja JSON.
            transcript.append({"start": float(segment.start), "end": float(segment.end), "text": text})

        if progress_callback and duration > 0:
            progress = max(progress, min(segment.end / duration, MAX_PROGRESS_BEFORE_SAVE))
            progress_callback(progress)

    if transcript:
        validate_segments(transcript, audio_path.name)
    return TranscriptionResult(transcript, duration, getattr(info, "duration_after_vad", None))


def transcribe_audio(audio_path, output_path, model=None, progress_callback=None, *, config=None):
    audio_path = Path(audio_path)
    output_path = Path(output_path)

    if not audio_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku audio: {audio_path}")

    config = config or TranscriptionConfig.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if model is None:
        logger.info("Ładowanie modelu Whisper...")
        model = load_whisper_model(config=config)

    logger.info("Rozpoczynam transkrypcję...")
    transcript = run_transcription(model, audio_path, config, progress_callback).segments

    validate_segments(transcript, output_path.name)
    file = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent, suffix=".tmp", delete=False
    )
    temp_path = Path(file.name)
    try:
        with file:
            json.dump(transcript, file, ensure_ascii=False, indent=4)
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)

    if progress_callback:
        progress_callback(1.0)

    logger.info("Transkrypcja zakończona!")
    return output_path
