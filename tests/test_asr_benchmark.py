import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from benchmarks import benchmark_asr, compare_asr_runs
from tests.asr_fixtures import write_dataset, write_wav


class FakeEngine:
    """Zwraca segmenty leniwie, jak faster-whisper."""

    def __init__(self, texts, failure=None):
        self.model = SimpleNamespace(device="cpu", compute_type="int8_float32")
        self.texts, self.failure = texts, failure
        self.finished = 0

    def transcribe(self, path, **options):
        def segments():
            name = Path(path).stem
            if self.failure and name == "b":
                raise self.failure
            if self.texts.get(name):
                yield SimpleNamespace(start=0.0, end=1.0, text=self.texts[name])
            self.finished += 1
        return segments(), SimpleNamespace(duration=1.0, duration_after_vad=1.0)


GOOD = {"a": "nerw błędny unerwia serce"}
BAD = {"a": "nerw biedny unerwia", "b": "dziękuję za uwagę"}


@pytest.fixture
def bench(tmp_path, monkeypatch):
    dataset = write_dataset(tmp_path / "data")
    state = SimpleNamespace(loads=[], engines=[], texts={"small": GOOD, "medium": BAD}, failure=None)

    def load(*, config):
        state.loads.append(config.model)
        state.engines.append(FakeEngine(state.texts[config.model], state.failure))
        return state.engines[-1]

    monkeypatch.setattr(benchmark_asr, "load_whisper_model", load)
    monkeypatch.setattr(benchmark_asr, "locate_model", lambda name, allow: (
        name, {"name": name, "repository": "test/" + name, "revision": "abc", "weights_sha256": None,
               "download_seconds": None}))
    monkeypatch.setattr(benchmark_asr.ctranslate2, "get_supported_compute_types", lambda device: {"int8"})

    def run(*arguments):
        directory, code = benchmark_asr.main(
            ["--dataset", str(dataset), "--output", str(tmp_path / "runs"), *arguments])
        return directory, code, json.loads((directory / "report.json").read_text(encoding="utf-8"))

    state.run, state.dataset = run, dataset
    return state


def test_full_run(bench):
    directory, code, report = bench.run("--models", "small", "medium", "--repeats", "2")
    assert code == 0 and report["status"] == "completed"
    assert bench.loads == ["small", "medium"]
    assert bench.engines[0].finished == 4  # dwie próbki, dwa powtórzenia, generator wyczerpany
    small, medium = report["configurations"]
    assert [row["id"] for row in small["results"]] == [row["id"] for row in medium["results"]] == ["a", "b"]
    assert small["summary"]["wer"] == 0 and small["summary"]["term_recall"] == 1
    assert medium["summary"]["wer"] == 0.5 and medium["summary"]["term_recall"] == 0
    assert medium["summary"]["no_speech_hypothesis_words"] == 3
    row = small["results"][0]
    assert len(row["transcription_seconds_runs"]) == 2 and row["identical_repeats"] is True
    assert row["rtf"] == pytest.approx(row["transcription_seconds"] / 1.0)
    assert small["summary"]["audio_seconds"] == 3
    assert report["dataset"]["samples"][0]["audio_sha256"]
    # Treść transkrypcji trafia tylko do transcripts/.
    assert "unerwia" not in (directory / "report.json").read_text(encoding="utf-8")
    transcript = json.loads((directory / row["transcript"]).read_text(encoding="utf-8"))
    assert transcript["segments"][0]["text"] == GOOD["a"]


def test_report_files(bench):
    directory, _, _ = bench.run()
    for name in ("quality.png", "performance.png"):
        assert (directory / name).read_bytes().startswith(b"\x89PNG")
    for name in ("summary.csv", "samples.csv", "terms.csv"):
        assert (directory / name).read_bytes().startswith(b"\xef\xbb\xbf")
    assert pd.read_csv(directory / "summary.csv").loc[0, "wer"] == 0
    samples = pd.read_csv(directory / "samples.csv")
    assert list(samples["id"]) == ["a", "b"] and pd.isna(samples.loc[1, "wer"])
    with (directory / "terms.csv").open(encoding="utf-8-sig", newline="") as file:
        assert next(csv.DictReader(file))["term"] == "nerw błędny"


def test_one_model_instance_for_inference_variants(bench):
    _, _, report = bench.run("--beam-size", "1", "3", "5")
    assert bench.loads == ["small"]
    assert [entry["model_reused"] for entry in report["configurations"]] == [False, True, True]
    assert [entry["inference_options"]["beam_size"] for entry in report["configurations"]] == [1, 3, 5]


def test_failed_sample_leaves_aggregates_unavailable(bench):
    bench.failure = RuntimeError("awaria")
    _, code, report = bench.run()
    entry = report["configurations"][0]
    assert code == 1 and report["status"] == "completed_with_errors"
    assert [row["status"] for row in entry["results"]] == ["ok", "failed"]
    assert entry["summary"]["complete"] is False and "wer" not in entry["summary"]


def test_interrupt_writes_partial_report(bench):
    bench.failure = KeyboardInterrupt()
    _, code, report = bench.run("--models", "small", "medium")
    assert code == 130 and report["status"] == "interrupted"
    assert report["configurations"][0]["summary"]["completed_samples"] == 1
    assert bench.loads == ["small"]


def test_model_load_failure_does_not_switch_model(bench):
    del bench.texts["small"]
    _, code, report = bench.run("--models", "small", "medium")
    broken, working = report["configurations"]
    assert code == 1 and "KeyError" in broken["error"] and not broken["results"]
    assert working["summary"]["complete"] is True


@pytest.mark.parametrize("device, compute_type", [("cuda", "int8"), ("cpu", "float32")])
def test_silent_backend_change_is_an_error(bench, monkeypatch, device, compute_type):
    def load(*, config):
        engine = FakeEngine(GOOD)
        engine.model = SimpleNamespace(device=device, compute_type=compute_type)
        return engine
    monkeypatch.setattr(benchmark_asr, "load_whisper_model", load)
    _, code, report = bench.run()
    assert code == 1 and "Silnik wybrał" in report["configurations"][0]["error"]


def test_experiment_file_ignores_environment(bench, tmp_path, monkeypatch):
    monkeypatch.setenv("LECTUREAI_WHISPER_MODEL", "medium")
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps({"version": 1, "base": {"beam_size": 2}, "variants": [
        {"name": "bez"}, {"name": "prompt", "initial_prompt": "Wykład."}]}), encoding="utf-8")
    _, _, report = bench.run("--config", str(path))
    assert [entry["name"] for entry in report["configurations"]] == ["bez", "prompt"]
    assert report["configurations"][1]["config"]["initial_prompt"] == "Wykład."
    assert bench.loads == ["small"]


@pytest.mark.parametrize("arguments", [
    ["--device", "cuda"], ["--compute-type", "float16"], ["--repeats", "0"], ["--beam-size", "0"],
    ["--models", "small", "medium", "--beam-size", "1", "5"], ["--config", "brak.json"],
])
def test_invalid_arguments_stop_before_measurement(bench, monkeypatch, arguments):
    monkeypatch.setattr(benchmark_asr.ctranslate2, "get_cuda_device_count", lambda: 0)
    with pytest.raises(SystemExit):
        bench.run(*arguments)
    assert bench.loads == [] and not (bench.dataset.parent.parent / "runs").exists()


def test_model_is_never_downloaded_without_consent(monkeypatch):
    calls = []

    def download(name, local_files_only=False):
        calls.append(local_files_only)
        raise FileNotFoundError(name)

    monkeypatch.setattr(benchmark_asr, "download_model", download)
    with pytest.raises(ValueError, match="--allow-download"):
        benchmark_asr.locate_model("medium")
    with pytest.raises(ValueError, match="Nieznany model"):
        benchmark_asr.locate_model("huge")
    assert calls == [True]


def test_model_identity(tmp_path, monkeypatch):
    snapshot = tmp_path / "models--Org--name/snapshots/123abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"x")
    monkeypatch.setattr(benchmark_asr, "download_model", lambda name, local_files_only=False: str(snapshot))
    _, identity = benchmark_asr.locate_model("small")
    assert (identity["repository"], identity["revision"]) == ("Org/name", "123abc")
    _, local = benchmark_asr.locate_model(str(snapshot))
    assert local["revision"] is None and len(local["weights_sha256"]) == 64


def test_requested_model_names_are_supported():
    assert {"small", "medium", "large-v3", "large-v3-turbo"} <= set(benchmark_asr.available_models())


def test_compare_matching_runs(bench, tmp_path, capsys):
    first, _, _ = bench.run("--models", "small")
    second, _, _ = bench.run("--models", "medium")
    output = tmp_path / "comparison.csv"
    rows = compare_asr_runs.main([str(first), str(second), "--output", str(output)])
    assert rows[1]["delta_wer"] == 0.5 and rows[1]["delta_term_recall"] == -1
    assert len(pd.read_csv(output)) == 2
    assert "WER" in capsys.readouterr().out


def test_dominance_requires_every_metric():
    def row(name, wer, rtf):
        return {"run": "r", "configuration": name, "wer": wer, "rtf": rtf}
    rows = [row("dokładna", 0.1, 2), row("szybka", 0.2, 1), row("słaba", 0.3, 3), row("brak", None, 1)]
    assert [len(compare_asr_runs.dominated_by(item, rows, ["wer", "rtf"])) for item in rows] == [0, 0, 2, 0]


@pytest.mark.parametrize("change, message", [
    (lambda d: (d / "references/a.txt").write_text("Nerw błędny unerwia płuca.", encoding="utf-8"), "referencje"),
    (lambda d: write_wav(d / "audio/a.wav", 1, 7), "audio"),
])
def test_compare_rejects_different_data(bench, capsys, change, message):
    first, _, _ = bench.run()
    change(bench.dataset.parent)
    second, _, _ = bench.run()
    with pytest.raises(SystemExit):
        compare_asr_runs.main([str(first), str(second)])
    assert message in capsys.readouterr().err


def test_compare_rejects_normalization_and_split(bench):
    _, _, report = bench.run()
    other = json.loads(json.dumps(report))
    other["normalization"]["version"] = "inna"
    other["dataset"]["split"] = "test"
    with pytest.raises(ValueError, match="normalizacji.*split"):
        compare_asr_runs.compare([report, other])


def test_compare_warns_about_hardware(bench):
    _, _, report = bench.run("--models", "small", "medium")
    other = json.loads(json.dumps(report))
    other["environment"]["hardware"]["processor"] = "inny"
    rows, warnings = compare_asr_runs.compare([report, other])
    assert any("sprzęt" in warning for warning in warnings)
    assert all(row["delta_rtf"] is None for row in rows) and rows[1]["delta_wer"] == 0.5


@pytest.mark.real_model
def test_real_engine_on_synthetic_silence(tmp_path):
    """Sprawdza zgodność z silnikiem, a nie jakość rozpoznawania."""
    try:
        benchmark_asr.locate_model("small")
    except ValueError as error:
        pytest.skip(str(error))

    def only_silence(data):
        data["samples"] = data["samples"][1:2]

    dataset = write_dataset(tmp_path, only_silence)
    directory, code = benchmark_asr.main(["--dataset", str(dataset), "--output", str(tmp_path / "runs")])
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    entry = report["configurations"][0]
    assert code == 0 and entry["load_seconds"] > 0 and entry["results"][0]["transcription_seconds"] > 0
    assert (entry["effective_device"], entry["effective_compute_type"]) == ("cpu", "int8_float32")
