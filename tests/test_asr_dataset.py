import json
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest

from benchmarks import asr_dataset, prepare_asr_sample
from benchmarks.asr_dataset import DatasetError, load_dataset, select_samples
from tests.asr_fixtures import write_dataset, write_wav


def test_valid_dataset_resolves_paths_from_manifest(tmp_path, monkeypatch):
    path = write_dataset(tmp_path / "zbiór")
    monkeypatch.chdir(tmp_path)
    dataset = load_dataset(path)
    first, silent, _ = dataset.samples
    assert first.audio == (tmp_path / "zbiór/audio/a.wav").resolve()
    assert (first.duration, silent.duration) == (1, 2)
    assert silent.no_speech and silent.reference is None
    assert not dataset.warnings
    assert [sample.id for sample in select_samples(dataset, "test")] == ["c"]
    assert "Nerw błędny unerwia" not in json.dumps(first.describe(), ensure_ascii=False)


def test_existing_audio_can_stay_outside_dataset(tmp_path):
    original = write_wav(tmp_path / "output/old.wav", 1, 9)
    before = original.read_bytes()
    path = write_dataset(tmp_path / "evaluation/asr",
                         lambda d: d["samples"][0].update(audio="../../output/old.wav"))
    assert load_dataset(path).samples[0].audio == original.resolve()
    assert original.read_bytes() == before


def sample(index, **values):
    return lambda data: data["samples"][index].update(values)


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(version=2), "wersja"),
    (lambda d: d.update(version=True), "wersja"),
    (lambda d: d.update(samples=[]), "samples"),
    (lambda d: d.update(name=""), "name"),
    (lambda d: d.update(extra=1), "nieznane pola"),
    (sample(1, id="A"), "powtórzony identyfikator"),
    (sample(0, id="../a"), "id może"),
    (sample(0, split="train"), "split"),
    (sample(0, tags="medical"), "tags"),
    (sample(0, reference_verified="tak"), "reference_verified"),
    (sample(0, refrence="x"), "nieznane pola"),
    (sample(0, audio="audio/brak.wav"), "nie znaleziono pliku audio"),
    (sample(0, reference="references/brak.txt"), "referencji"),
    (sample(0, reference=None), "no_speech"),
    (sample(1, reference="references/a.txt"), "no_speech"),
    (sample(0, medical_terms=[{"text": "nerw błędny", "expected_count": 2}]), "znaleziono 1"),
    (sample(0, medical_terms=[{"text": "nerw błędny", "expected_count": 0}]), "expected_count"),
    (sample(0, medical_terms=[{"text": "", "expected_count": 1}]), "text"),
    (sample(0, medical_terms=[{"text": "serce", "expected_count": 1}] * 2), "więcej niż raz"),
    (sample(0, medical_terms=[{"text": "serce", "forms": [], "expected_count": 1}]), "forms"),
    (sample(2, audio="audio/a.wav"), "identyczne audio w zbiorach dev i test"),
])
def test_invalid_dataset(tmp_path, change, message):
    with pytest.raises(DatasetError, match=message):
        load_dataset(write_dataset(tmp_path, change))


def test_all_problems_are_reported_together(tmp_path):
    def change(data):
        data["samples"][0]["split"] = "x"
        data["samples"][2]["audio"] = "brak.wav"
    with pytest.raises(DatasetError) as error:
        load_dataset(write_dataset(tmp_path, change))
    assert len(error.value.problems) == 2


@pytest.mark.parametrize("content", [b"", b"to nie jest audio"])
def test_damaged_audio(tmp_path, content):
    path = write_dataset(tmp_path)
    (tmp_path / "audio/a.wav").write_bytes(content)
    with pytest.raises(DatasetError, match="audio"):
        load_dataset(path)


def test_zero_length_audio(tmp_path):
    path = write_dataset(tmp_path)
    write_wav(tmp_path / "audio/a.wav", 0)
    with pytest.raises(DatasetError, match="audio"):
        load_dataset(path)


def test_empty_verified_reference_is_not_silence(tmp_path):
    path = write_dataset(tmp_path)
    (tmp_path / "references/a.txt").write_text(" \n", encoding="utf-8")
    with pytest.raises(DatasetError, match="pusta"):
        load_dataset(path)


def test_unverified_reference_never_reaches_metrics(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path, sample(0, reference_verified=False)))
    assert any("niezweryfikowana" in warning for warning in dataset.warnings)
    with pytest.raises(DatasetError, match="--skip-unverified"):
        select_samples(dataset, "dev")
    assert [item.id for item in select_samples(dataset, "dev", skip_unverified=True)] == ["b"]


def test_leakage_warnings(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path, sample(2, source="W1")))
    assert any("tego samego nagrania" in warning for warning in dataset.warnings)
    shutil.copy(tmp_path / "audio/a.wav", tmp_path / "audio/b.wav")
    assert any("w jednym zbiorze" in warning for warning in load_dataset(tmp_path / "dataset.json").warnings)


def test_validation_command(tmp_path, capsys):
    path = write_dataset(tmp_path)
    assert asr_dataset.main(["--dataset", str(path)]) == 0
    assert "dev: próbek 2" in capsys.readouterr().out
    assert asr_dataset.main(["--dataset", str(tmp_path / "brak.json")]) == 1


def test_example_manifest_has_supported_format():
    path = Path(asr_dataset.__file__).parent / "example/asr_dataset.example.json"
    with pytest.raises(DatasetError) as error:
        load_dataset(path)
    # Przykład nie zawiera nagrań, więc jedynymi problemami są brakujące pliki.
    assert all("nie znaleziono" in problem for problem in error.value.problems)


def test_prepare_sample(tmp_path):
    recording = tmp_path / "wykład.mp4"
    recording.write_bytes(b"synthetic")
    dataset = tmp_path / "asr/dataset.json"
    arguments = [str(recording), "--start", "5", "--duration", "1", "--dataset", str(dataset)]

    def fake_ffmpeg(command, **_):
        write_wav(Path(command[-1]), 1, 4)

    with patch.object(prepare_asr_sample, "run_tool", side_effect=fake_ffmpeg):
        assert prepare_asr_sample.main([*arguments, "--id", "s1"]) == 0
        assert prepare_asr_sample.main([*arguments, "--id", "cisza", "--no-speech"]) == 0
        with pytest.raises(SystemExit):
            prepare_asr_sample.main([*arguments, "--id", "S1"])
    loaded = load_dataset(dataset)
    assert [(item.id, item.verified, item.no_speech) for item in loaded.samples] == [
        ("s1", False, False), ("cisza", False, True)]
    assert loaded.samples[0].source == "wykład"
    assert recording.read_bytes() == b"synthetic"
