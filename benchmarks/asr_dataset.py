"""Manifest zbioru ASR: wczytywanie i walidacja.

Sprawdzenie zbioru: python -m benchmarks.asr_dataset --dataset data/evaluation/asr/dataset_v1.json
"""
import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import sys

import av

from benchmarks.asr_metrics import find_occurrences, normalize, term_forms

MANIFEST_VERSION = 1
SPLITS = ("dev", "test")
DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "data/evaluation/asr/dataset_v1.json"
_MANIFEST_KEYS = {"version", "name", "language", "samples"}
_SAMPLE_KEYS = {"id", "audio", "reference", "reference_verified", "split", "tags", "medical_terms",
                "no_speech", "source", "notes"}
_TERM_KEYS = {"text", "forms", "expected_count"}


class DatasetError(ValueError):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("Niepoprawny zbiór ASR:\n" + "\n".join(f"- {item}" for item in self.problems))


@dataclass(frozen=True)
class Sample:
    id: str
    audio: Path
    reference: str | None
    split: str
    tags: tuple
    terms: tuple
    no_speech: bool
    verified: bool
    source: str | None
    duration: float
    audio_sha256: str
    reference_sha256: str | None

    def describe(self):
        """Opis do raportu, bez treści referencji."""
        return {
            "id": self.id, "split": self.split, "tags": list(self.tags), "source": self.source,
            "no_speech": self.no_speech, "duration_seconds": self.duration,
            "audio_sha256": self.audio_sha256, "reference_sha256": self.reference_sha256,
            "medical_terms": list(self.terms),
        }


@dataclass(frozen=True)
class Dataset:
    name: str
    language: str
    path: Path
    manifest_sha256: str
    samples: tuple
    warnings: tuple


def measure_audio(path):
    """Długość w sekundach po pełnym zdekodowaniu, co wykrywa też uszkodzony plik."""
    with av.open(str(path)) as container:
        return sum(frame.samples / frame.sample_rate for frame in container.decode(audio=0))


def _read_manifest(path):
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
    except FileNotFoundError as error:
        raise DatasetError([f"nie znaleziono manifestu {path}"]) from error
    except (OSError, ValueError) as error:
        raise DatasetError([f"nie można odczytać manifestu {path.name}: {error}"]) from error
    if not isinstance(data, dict):
        raise DatasetError(["manifest musi być obiektem JSON"])
    if type(data.get("version")) is not int or data["version"] != MANIFEST_VERSION:
        raise DatasetError([f"nieobsługiwana wersja formatu: {data.get('version')!r}, "
                            f"oczekiwano {MANIFEST_VERSION}"])
    return data, sha256(raw).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _check_terms(terms, reference, problem):
    if not isinstance(terms, list):
        problem("medical_terms musi być listą")
        return
    seen = set()
    for number, term in enumerate(terms, 1):
        label = f"termin nr {number}"
        if not isinstance(term, dict) or not _text(term.get("text")):
            problem(f"{label}: wymagane niepuste pole text")
            continue
        if unknown := set(term) - _TERM_KEYS:
            problem(f"{label}: nieznane pola {', '.join(sorted(unknown))}")
        forms = term.get("forms", [term["text"]])
        if not isinstance(forms, list) or not forms or not all(_text(f) and normalize(f) for f in forms):
            problem(f"{label}: forms musi być niepustą listą tekstów")
            continue
        count = term.get("expected_count")
        if type(count) is not int or count < 1:
            problem(f"{label}: expected_count musi być dodatnią liczbą całkowitą")
            continue
        keys = {normalize(form) for form in forms}
        if keys & seen:
            problem(f"{label}: ta sama forma została oznaczona więcej niż raz")
        seen |= keys
        if reference is not None:
            found = len(find_occurrences(normalize(reference).split(), term_forms(term)))
            if found != count:
                problem(f"{label}: expected_count={count}, a w referencji znaleziono {found}")


def _load_sample(item, base, problems):
    name = item.get("id")
    label = name if isinstance(name, str) else "?"
    start = len(problems)

    def problem(message):
        problems.append(f"{label}: {message}")

    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        problem("id może zawierać tylko litery A-Z, cyfry, '_' i '-'")
    if unknown := set(item) - _SAMPLE_KEYS:
        problem(f"nieznane pola: {', '.join(sorted(unknown))}")
    if item.get("split") not in SPLITS:
        problem(f"split musi być jednym z: {', '.join(SPLITS)}")
    for key in ("reference_verified", "no_speech"):
        if type(item.get(key, False)) is not bool:
            problem(f"{key} musi być wartością true lub false")
    tags = item.get("tags", [])
    if not isinstance(tags, list) or not all(_text(tag) for tag in tags):
        problem("tags musi być listą niepustych tekstów")
    source = item.get("source")
    if source is not None and not _text(source):
        problem("source musi być niepustym tekstem albo null")

    no_speech = item.get("no_speech", False) is True
    terms = item.get("medical_terms", [])
    reference = reference_hash = None
    if no_speech:
        if item.get("reference") is not None or terms:
            problem("próbka no_speech nie może mieć reference ani medical_terms")
    else:
        if not _text(item.get("reference")):
            problem("brak ścieżki reference (cisza wymaga no_speech: true)")
        else:
            try:
                raw = (base / item["reference"]).read_bytes()
                reference = raw.decode("utf-8-sig")
                reference_hash = sha256(raw).hexdigest()
            except OSError:
                problem("nie znaleziono lub nie można odczytać pliku referencji")
            except UnicodeDecodeError:
                problem("referencja musi być zapisana w UTF-8")
        verified = item.get("reference_verified") is True
        if reference is not None and verified and not normalize(reference):
            problem("zweryfikowana referencja jest pusta (cisza wymaga no_speech: true)")
        _check_terms(terms, reference if verified else None, problem)

    duration, audio_hash, audio = 0.0, None, None
    if not _text(item.get("audio")):
        problem("brak ścieżki audio")
    else:
        audio = (base / item["audio"]).resolve()
        if not audio.is_file():
            problem("nie znaleziono pliku audio")
        else:
            try:
                duration = float(measure_audio(audio))
            except (av.FFmpegError, IndexError, OSError, ValueError) as error:
                problem(f"nie można zdekodować audio ({type(error).__name__})")
            else:
                if not duration > 0:
                    problem("audio ma zerową długość")
            with audio.open("rb") as stream:
                audio_hash = file_digest(stream, "sha256").hexdigest()
    if len(problems) > start:
        return None
    return Sample(name, audio, reference, item["split"], tuple(tags), tuple(terms), no_speech,
                  item.get("reference_verified") is True, source, duration, audio_hash, reference_hash)


def _check_leakage(samples, problems, warnings):
    by_hash, by_source = {}, {}
    for sample in samples:
        by_hash.setdefault(sample.audio_sha256, []).append(sample)
        if sample.source:
            by_source.setdefault(sample.source.strip().casefold(), []).append(sample)
    for group in by_hash.values():
        if len(group) > 1:
            ids = ", ".join(sample.id for sample in group)
            if len({sample.split for sample in group}) > 1:
                problems.append(f"identyczne audio w zbiorach dev i test: {ids}")
            else:
                warnings.append(f"identyczne audio w jednym zbiorze: {ids}")
    for group in by_source.values():
        if len({sample.split for sample in group}) > 1:
            warnings.append("fragmenty tego samego nagrania (source) w dev i test: "
                            + ", ".join(sample.id for sample in group))
    for sample in samples:
        if not sample.source:
            warnings.append(f"{sample.id}: brak source, nie można sprawdzić przecieku nagrania między zbiorami")


def load_dataset(path):
    """Waliduje cały manifest i zgłasza wszystkie znalezione problemy jednocześnie.

    Niezweryfikowana referencja jest ostrzeżeniem. Decyzję o jej odrzuceniu podejmuje select_samples().
    """
    path = Path(path)
    data, digest = _read_manifest(path)
    problems, warnings, samples = [], [], []
    if unknown := set(data) - _MANIFEST_KEYS:
        problems.append(f"nieznane pola manifestu: {', '.join(sorted(unknown))}")
    for key in ("name", "language"):
        if not _text(data.get(key)):
            problems.append(f"{key} musi być niepustym tekstem")
    items = data.get("samples")
    if not isinstance(items, list) or not items:
        raise DatasetError([*problems, "samples musi być niepustą listą"])
    ids = set()
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict):
            problems.append(f"próbka nr {number} musi być obiektem")
            continue
        key = str(item.get("id")).casefold()  # Windows nie rozróżnia wielkości liter w nazwach plików
        if key in ids:
            problems.append(f"powtórzony identyfikator: {item.get('id')}")
        ids.add(key)
        if sample := _load_sample(item, path.parent, problems):
            samples.append(sample)
    _check_leakage(samples, problems, warnings)
    if problems:
        raise DatasetError(problems)
    warnings.extend(f"{sample.id}: referencja niezweryfikowana" for sample in samples if not sample.verified)
    return Dataset(data["name"], data["language"], path, digest, tuple(samples), tuple(warnings))


def select_samples(dataset, split, skip_unverified=False):
    """Próbki do pomiaru. Niezweryfikowane nigdy nie trafiają do metryk jakości."""
    selected = [sample for sample in dataset.samples if sample.split == split]
    unverified = [sample.id for sample in selected if not sample.verified]
    if unverified and not skip_unverified:
        raise DatasetError([f"brak zweryfikowanej referencji: {', '.join(unverified)}. Sprawdź je i ustaw "
                            "reference_verified: true albo użyj --skip-unverified"])
    selected = [sample for sample in selected if sample.verified]
    if not selected:
        raise DatasetError([f"brak zweryfikowanych próbek w zbiorze {split}"])
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args(argv)
    try:
        dataset = load_dataset(args.dataset)
    except DatasetError as error:
        print(error, file=sys.stderr)
        return 1
    for warning in dataset.warnings:
        print(f"Ostrzeżenie: {warning}")
    for split in SPLITS:
        samples = [sample for sample in dataset.samples if sample.split == split]
        print(f"{split}: próbek {len(samples)}, zweryfikowanych {sum(s.verified for s in samples)}, "
              f"bez mowy {sum(s.no_speech for s in samples)}, "
              f"łącznie {sum(s.duration for s in samples):.1f} s audio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
