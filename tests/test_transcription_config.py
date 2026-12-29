import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from lectureai import transcription
from lectureai.transcription import TranscriptionError, load_whisper_model, run_transcription, transcribe_audio
from lectureai.transcription_config import (
    CONFIG_FILE_VARIABLE, ENVIRONMENT, TranscriptionConfig, VadConfig,
)

SEGMENT = SimpleNamespace(start=0.0, end=1.0, text=" test ")
INFO = SimpleNamespace(duration=2.0, duration_after_vad=1.5)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for variable in (*ENVIRONMENT.values(), CONFIG_FILE_VARIABLE):
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "audio.wav"
    path.touch()
    return path


def engine(segments):
    model = Mock()
    model.transcribe.return_value = (iter(segments), INFO)
    return model


def test_defaults_match_previous_behaviour():
    config = TranscriptionConfig.resolve()
    assert (config.model, config.device, config.compute_type) == ("small", "cpu", "int8")
    options = config.inference_options()
    assert (options["language"], options["beam_size"], options["vad_filter"]) == ("pl", 5, True)
    # Pozostałe wartości są domyślnymi wartościami faster-whisper.
    assert options["condition_on_previous_text"] is True
    assert options["initial_prompt"] is None and options["word_timestamps"] is False
    assert "vad_parameters" not in options


def test_options_exist_in_installed_faster_whisper():
    import inspect
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions

    config = TranscriptionConfig(vad=VadConfig(0.4, 100, 500, 200))
    options = config.inference_options()
    assert set(options) <= set(inspect.signature(WhisperModel.transcribe).parameters)
    assert "cpu_threads" in inspect.signature(WhisperModel.__init__).parameters
    VadOptions(**options["vad_parameters"])


def test_precedence(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model": "file", "device": "cuda", "beam_size": 3,
                                "vad": {"threshold": 0.4}}), encoding="utf-8")
    monkeypatch.setenv(CONFIG_FILE_VARIABLE, str(path))
    monkeypatch.setenv("LECTUREAI_WHISPER_MODEL", "env")
    monkeypatch.setenv("LECTUREAI_DEVICE", "")
    config = TranscriptionConfig.resolve()
    assert (config.model, config.device, config.beam_size, config.compute_type) == ("env", "cuda", 3, "int8")
    assert config.inference_options()["vad_parameters"] == {"threshold": 0.4}
    assert TranscriptionConfig.resolve(model="explicit", beam_size=None).model == "explicit"


@pytest.mark.parametrize("values", [
    {"model": " "}, {"device": "gpu"}, {"compute_type": "int4"}, {"beam_size": 0}, {"beam_size": True},
    {"cpu_threads": -1}, {"language": "PL"}, {"vad_filter": "tak"}, {"initial_prompt": ""},
    {"unknown": 1}, {"vad": {"threshold": 2}}, {"vad": {"speech_pad_ms": -1}}, {"vad": {"x": 1}}, {"vad": None},
])
def test_invalid_configuration(values):
    with pytest.raises(ValueError):
        TranscriptionConfig.from_dict(values)


def test_invalid_config_file(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setenv(CONFIG_FILE_VARIABLE, str(path))
    with pytest.raises(ValueError, match=CONFIG_FILE_VARIABLE):
        TranscriptionConfig.resolve()
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        TranscriptionConfig.resolve()


def test_load_model_keeps_positional_arguments(monkeypatch):
    monkeypatch.setenv("LECTUREAI_COMPUTE_TYPE", "float32")
    with patch.object(transcription, "WhisperModel") as whisper:
        load_whisper_model("medium", "cuda")
        whisper.assert_called_with("medium", device="cuda", compute_type="float32", cpu_threads=0)
        load_whisper_model("base", config=TranscriptionConfig(model="tiny", cpu_threads=2))
        whisper.assert_called_with("base", device="cpu", compute_type="int8", cpu_threads=2)


def test_model_is_reused_and_config_forwarded(audio, tmp_path):
    model = Mock()
    model.transcribe.side_effect = lambda *a, **k: (iter([SEGMENT]), INFO)
    config = TranscriptionConfig(beam_size=2, initial_prompt="Wykład.")
    with patch.object(transcription, "WhisperModel") as whisper:
        for name in ("a.json", "b.json"):
            transcribe_audio(audio, tmp_path / name, model=model, config=config)
        whisper.assert_not_called()
    assert model.transcribe.call_count == 2
    assert model.transcribe.call_args.kwargs["beam_size"] == 2
    assert model.transcribe.call_args.kwargs["initial_prompt"] == "Wykład."


def test_numpy_timestamps_are_serializable(audio):
    segment = SimpleNamespace(start=np.float64(0.5), end=np.float64(1), text="x")
    result = run_transcription(engine([segment]), audio, TranscriptionConfig(word_timestamps=True))
    assert type(result.segments[0]["start"]) is float
    assert (result.text, result.duration, result.duration_after_vad) == ("x", 2.0, 1.5)


def failing_segments():
    yield SEGMENT
    raise RuntimeError("awaria")


@pytest.mark.parametrize("segments, error", [
    (failing_segments, TranscriptionError),
    (lambda: [], ValueError),
    (lambda: [SimpleNamespace(start=2.0, end=1.0, text="x")], ValueError),
    (lambda: [SimpleNamespace(start=float("nan"), end=1.0, text="x")], ValueError),
])
def test_failure_preserves_previous_transcript(audio, tmp_path, segments, error):
    output = tmp_path / "out" / "t.json"
    output.parent.mkdir()
    output.write_text("poprzednia", encoding="utf-8")
    progress = []
    with pytest.raises(error):
        transcribe_audio(audio, output, model=engine(segments()), progress_callback=progress.append)
    assert output.read_text(encoding="utf-8") == "poprzednia"
    assert list(output.parent.iterdir()) == [output]
    assert 1.0 not in progress


@pytest.mark.parametrize("error", [OSError("dysk"), KeyboardInterrupt()])
def test_failed_save_preserves_previous_transcript(audio, tmp_path, error):
    output = tmp_path / "out" / "t.json"
    output.parent.mkdir()
    output.write_text("poprzednia", encoding="utf-8")
    progress = []
    with patch.object(transcription.json, "dump", side_effect=error), pytest.raises(type(error)):
        transcribe_audio(audio, output, model=engine([SEGMENT]), progress_callback=progress.append)
    assert output.read_text(encoding="utf-8") == "poprzednia"
    assert list(output.parent.iterdir()) == [output]
    assert 1.0 not in progress


def test_progress_is_monotonic_and_finishes_after_save(audio, tmp_path):
    output = tmp_path / "t.json"
    segments = [SimpleNamespace(start=0, end=end, text="x") for end in (1.0, 0.5, 5.0)]
    seen = []
    transcribe_audio(audio, output, model=engine(segments),
                     progress_callback=lambda value: seen.append((value, output.is_file())))
    values = [value for value, _ in seen]
    assert values == sorted(values) and values[0] == 0.5
    assert seen[-1] == (1.0, True)
    assert all(value < 1 and not saved for value, saved in seen[:-1])


def test_damaged_and_missing_audio(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_transcription(Mock(), tmp_path / "missing.wav", TranscriptionConfig())
    damaged = tmp_path / "damaged.wav"
    damaged.write_bytes(b"to nie jest audio")
    from faster_whisper.audio import decode_audio
    model = Mock()
    model.transcribe.side_effect = lambda path, **_: decode_audio(path)
    with pytest.raises(TranscriptionError, match="damaged.wav"):
        run_transcription(model, damaged, TranscriptionConfig())
