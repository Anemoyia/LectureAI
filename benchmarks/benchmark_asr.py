"""Powtarzalny pomiar jakości i wydajności transkrypcji faster-whisper.

Uruchamiaj z katalogu repozytorium: python -m benchmarks.benchmark_asr
Zmienne środowiskowe LECTUREAI_* są tu celowo pomijane, a pełną konfigurację zapisuje raport.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import ctranslate2
from faster_whisper.utils import available_models, download_model

try:
    import psutil
except ImportError:
    psutil = None

from benchmarks.asr_dataset import DEFAULT_DATASET, SPLITS, DatasetError, load_dataset, select_samples
from benchmarks.asr_metrics import (
    NORMALIZATION_RULES, NORMALIZATION_VERSION, normalize, score_sample, summarize_quality,
)
from benchmarks.asr_report import write_tables
from lectureai.transcription import load_whisper_model, run_transcription
from lectureai.transcription_config import COMPUTE_TYPES, TranscriptionConfig

ROOT = Path(__file__).resolve().parents[1]
REPORT_VERSION = 1
EXPERIMENT_VERSION = 1


class PeakMemory:
    """Szczytowy RSS procesu próbkowany co 50 ms. Nie obejmuje VRAM ani innych procesów."""

    def __enter__(self):
        self.peak = None
        self._stop = Event()
        self._thread = None
        if psutil is not None:
            self._process = psutil.Process()
            self.peak = self._process.memory_info().rss
            self._thread = Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def _sample(self):
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, self._process.memory_info().rss)

    def __exit__(self, *_):
        self._stop.set()
        if self._thread:
            self._thread.join()
            self.peak = max(self.peak, self._process.memory_info().rss)


def megabytes(value):
    return None if value is None else round(value / 1024 ** 2, 1)


def git_state():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment():
    return {
        "git": git_state(),
        "python": platform.python_version(),
        "packages": {name: package_version(name) for name in
                     ("faster-whisper", "ctranslate2", "onnxruntime", "av", "jiwer")},
        "os": platform.platform(),
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "physical_cores": psutil.cpu_count(logical=False) if psutil else None,
            "logical_cores": os.cpu_count(),
            "ram_mb": megabytes(psutil.virtual_memory().total) if psutil else None,
            "cuda_devices": ctranslate2.get_cuda_device_count(),
        },
    }


def check_hardware(config):
    """Zgłasza błąd zamiast pozwolić na wybór innego urządzenia lub typu obliczeń."""
    if config.device == "auto" or config.compute_type in ("auto", "default"):
        raise ValueError("Benchmark wymaga jawnego device i compute_type, bez auto i default.")
    if config.device == "cuda" and ctranslate2.get_cuda_device_count() == 0:
        raise ValueError("Wybrano device=cuda, ale CTranslate2 nie widzi karty CUDA.")
    try:
        supported = ctranslate2.get_supported_compute_types(config.device)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Urządzenie {config.device} jest niedostępne: {error}") from error
    if config.compute_type not in supported:
        raise ValueError(f"compute_type={config.compute_type} nie jest obsługiwany na {config.device}. "
                         f"Dostępne: {', '.join(sorted(supported))}.")


def locate_model(name, allow_download=False):
    """Zwraca katalog modelu i jego identyfikator. Bez zgody nie pobiera niczego z sieci."""
    directory = Path(name)
    if directory.is_dir():
        weights = directory / "model.bin"
        if not weights.is_file():
            raise ValueError(f"Katalog modelu {name} nie zawiera model.bin.")
        with weights.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        return directory, {"name": name, "repository": None, "revision": None, "weights_sha256": digest,
                           "download_seconds": None}
    if "/" not in name and "\\" not in name and name not in available_models():
        raise ValueError(f"Nieznany model {name}. Obsługiwane nazwy: {', '.join(available_models())}.")
    seconds = None
    try:
        path = Path(download_model(name, local_files_only=True))
        cached = (path / "model.bin").is_file()
    except (OSError, ValueError):
        cached = False
    if not cached:
        if not allow_download:
            raise ValueError(f"Modelu {name} nie ma w lokalnym cache. Dodaj --allow-download, aby go pobrać.")
        print(f"Pobieranie modelu {name}...")
        begin = perf_counter()
        path = Path(download_model(name))
        seconds = perf_counter() - begin
    # Układ cache Hugging Face: models--<organizacja>--<nazwa>/snapshots/<commit>
    snapshot = path.parent.name == "snapshots"
    return path, {
        "name": name,
        "repository": path.parents[1].name.removeprefix("models--").replace("--", "/") if snapshot else None,
        "revision": path.name if snapshot else None,
        "weights_sha256": None,
        "download_seconds": seconds,
    }


def experiment_configs(args, error):
    """Lista (nazwa, konfiguracja) z pliku eksperymentu albo z opcji CLI."""
    if args.config:
        given = [name for name in ("models", "device", "compute_type", "beam_size", "vad", "cpu_threads")
                 if getattr(args, name) is not None]
        if given:
            error("Parametry inferencji podaj w pliku --config albo w CLI, nie w obu miejscach.")
        try:
            data = json.loads(args.config.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as reason:
            error(f"Nie można wczytać pliku eksperymentu: {reason}")
        if not isinstance(data, dict) or data.get("version") != EXPERIMENT_VERSION or set(data) - {
                "version", "base", "variants"}:
            error(f"Plik eksperymentu wymaga version={EXPERIMENT_VERSION} oraz pól base i variants.")
        base, variants = data.get("base", {}), data.get("variants")
        if not isinstance(base, dict) or not isinstance(variants, list) or not variants:
            error("base musi być obiektem, a variants niepustą listą.")
        configs = []
        for variant in variants:
            if not isinstance(variant, dict) or not isinstance(variant.get("name"), str) or not variant["name"].strip():
                error("Każdy wariant wymaga pola name.")
            overrides = {key: value for key, value in variant.items() if key != "name"}
            try:
                configs.append((variant["name"].strip(), TranscriptionConfig.from_dict({**base, **overrides})))
            except (TypeError, ValueError) as reason:
                error(f"Wariant {variant['name']}: {reason}")
    else:
        models = list(dict.fromkeys(args.models or ["small"]))
        beams = list(dict.fromkeys(args.beam_size or [5]))
        vads = list(dict.fromkeys(args.vad or ["on"]))
        if sum(len(values) > 1 for values in (models, beams, vads)) > 1:
            error("Zmieniaj jeden parametr naraz. Inne zestawy opisz w pliku --config.")
        try:
            configs = [
                (f"{Path(model).name}-beam{beam}-vad_{vad}",
                 TranscriptionConfig(model=model, device=args.device or "cpu",
                                     compute_type=args.compute_type or "int8", beam_size=beam,
                                     vad_filter=vad == "on", cpu_threads=args.cpu_threads or 0))
                for model in models for beam in beams for vad in vads
            ]
        except ValueError as reason:
            error(str(reason))
    names = [name.casefold() for name, _ in configs]
    if len(set(names)) != len(names):
        error("Nazwy konfiguracji muszą być unikalne.")
    return configs


def model_key(config):
    return config.model, config.device, config.compute_type, config.cpu_threads


def measure_sample(model, config, sample, repeats):
    """Każde powtórzenie to nowa inferencja. Czas obejmuje dekodowanie audio, VAD i cały generator."""
    times, texts, first, peak = [], [], None, None
    for _ in range(repeats):
        with PeakMemory() as memory:
            begin = perf_counter()
            result = run_transcription(model, sample.audio, config)
            times.append(perf_counter() - begin)
        texts.append(result.text)
        first = first or result
        if memory.peak is not None:
            peak = max(peak or 0, memory.peak)
    seconds = median(times)
    row = {
        "id": sample.id, "status": "ok", "error": None,
        "duration_seconds": sample.duration,
        "duration_after_vad_seconds": first.duration_after_vad,
        "transcription_seconds": seconds, "transcription_seconds_runs": times,
        "rtf": seconds / sample.duration,
        "seconds_per_audio_minute": 60 * seconds / sample.duration,
        "peak_rss_mb": megabytes(peak),
        "identical_repeats": len(set(texts)) == 1 if repeats > 1 else None,
        "quality": score_sample(sample.reference or "", first.text, sample.terms, sample.no_speech),
    }
    return row, first


def summarize(rows, samples):
    """Agregaty tylko dla kompletu próbek, bo pominięcie nieudanej zniekształciłoby porównanie."""
    done = [row for row in rows if row["status"] == "ok"]
    summary = {"samples": len(samples), "completed_samples": len(done), "complete": len(done) == len(samples)}
    if not summary["complete"]:
        return summary
    audio = sum(row["duration_seconds"] for row in done)
    seconds = sum(row["transcription_seconds"] for row in done)
    peaks = [row["peak_rss_mb"] for row in done if row["peak_rss_mb"] is not None]
    return {
        **summary, **summarize_quality([row["quality"] for row in done]),
        "audio_seconds": audio, "transcription_seconds": seconds, "rtf": seconds / audio,
        "seconds_per_audio_minute": 60 * seconds / audio,
        "peak_rss_mb": max(peaks) if peaks else None,
    }


def write_transcript(directory, index, sample, result):
    data = {"sample": sample.id, "segments": result.segments, "normalization": NORMALIZATION_VERSION,
            "normalized_text": normalize(result.text)}
    path = directory / f"{index:02d}__{sample.id}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"{directory.name}/{path.name}"


def describe_error(error):
    return f"{type(error).__name__}: {error}"


def same_backend(config, device, compute_type):
    """CTranslate2 podaje int8 jako int8_<typ pozostałych warstw>, np. int8_float32 na CPU."""
    return device == config.device and (
        compute_type == config.compute_type
        or (config.compute_type == "int8" and compute_type.startswith("int8_")))


def run_configurations(report, configs, models, samples, repeats, transcripts):
    """Uzupełnia raport na bieżąco, aby przerwanie zachowało zebrane wyniki."""
    entries = []
    for index, (name, config) in enumerate(configs, 1):
        entry = {"index": index, "name": name, "config": config.to_dict(),
                 "inference_options": config.inference_options(), "model": models[config.model][1],
                 "effective_device": None, "effective_compute_type": None,
                 "load_seconds": None, "model_reused": False, "rss_before_load_mb": None,
                 "error": None, "results": [], "summary": summarize([], samples)}
        report["configurations"].append(entry)
        entries.append((entry, config))

    model = loaded = load = None
    # Stabilne grupowanie: model ładowany raz, a w pamięci pozostaje najwyżej jeden.
    keys = list(dict.fromkeys(model_key(config) for _, config in entries))
    for entry, config in sorted(entries, key=lambda item: keys.index(model_key(item[1]))):
        if loaded != model_key(config):
            model = loaded = None
            gc.collect()
            rss = megabytes(psutil.Process().memory_info().rss) if psutil else None
            print(f"[{entry['name']}] ładowanie modelu {config.model}")
            begin = perf_counter()
            try:
                model = load_whisper_model(config=replace(config, model=str(models[config.model][0])))
            except Exception as error:
                entry["error"] = describe_error(error)
                print(f"[{entry['name']}] błąd ładowania: {entry['error']}", file=sys.stderr)
                continue
            load = (perf_counter() - begin, rss, model.model.device, model.model.compute_type)
            loaded = model_key(config)
        else:
            entry["model_reused"] = True
        (entry["load_seconds"], entry["rss_before_load_mb"],
         entry["effective_device"], entry["effective_compute_type"]) = load
        if not same_backend(config, load[2], load[3]):
            entry["error"] = f"Silnik wybrał {load[2]}/{load[3]} zamiast {config.device}/{config.compute_type}."
            print(f"[{entry['name']}] {entry['error']}", file=sys.stderr)
            continue
        try:
            for number, sample in enumerate(samples, 1):
                try:
                    row, result = measure_sample(model, config, sample, repeats)
                    row["transcript"] = write_transcript(transcripts, entry["index"], sample, result)
                except Exception as error:
                    row = {"id": sample.id, "status": "failed", "error": describe_error(error)}
                    print(f"[{entry['name']}] {sample.id}: {row['error']}", file=sys.stderr)
                else:
                    print(f"[{entry['name']}] {number}/{len(samples)} {sample.id}: RTF {row['rtf']:.2f}")
                entry["results"].append(row)
        finally:
            entry["summary"] = summarize(entry["results"], samples)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--output", type=Path, default=ROOT / "data/evaluation/asr/runs")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--config", type=Path, help="Plik JSON z nazwanymi wariantami konfiguracji")
    parser.add_argument("--models", nargs="+", help="Domyślnie small")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Domyślnie cpu")
    parser.add_argument("--compute-type", choices=[t for t in COMPUTE_TYPES if t not in ("auto", "default")],
                        help="Domyślnie int8")
    parser.add_argument("--beam-size", type=int, nargs="+", help="Domyślnie 5")
    parser.add_argument("--vad", choices=("on", "off"), nargs="+", help="Domyślnie on")
    parser.add_argument("--cpu-threads", type=int, help="Domyślnie 0, czyli wybór biblioteki")
    parser.add_argument("--allow-download", action="store_true", help="Pozwól pobrać brakujące modele")
    parser.add_argument("--skip-unverified", action="store_true",
                        help="Pomiń próbki bez zweryfikowanej referencji zamiast zgłaszać błąd")
    return parser


def main(argv=None):
    """Zwraca (katalog, kod wyjścia): 0 komplet, 1 błędy pomiaru, 130 przerwanie."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("repeats musi być dodatnie.")
    configs = experiment_configs(args, parser.error)
    try:
        dataset = load_dataset(args.dataset)
        samples = select_samples(dataset, args.split, args.skip_unverified)
        if wrong := [name for name, config in configs if config.language != dataset.language]:
            raise ValueError(f"Język konfiguracji {', '.join(wrong)} różni się od języka zbioru.")
        for _, config in configs:
            check_hardware(config)
        models = {name: locate_model(name, args.allow_download)
                  for name in dict.fromkeys(config.model for _, config in configs)}
    except (DatasetError, ValueError, OSError) as error:
        parser.error(str(error))
    for warning in dataset.warnings:
        print(f"Ostrzeżenie: {warning}", file=sys.stderr)

    started = datetime.now(timezone.utc)
    begin = perf_counter()
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    directory = args.output / run_id
    transcripts = directory / "transcripts"
    transcripts.mkdir(parents=True)
    report = {
        "schema_version": REPORT_VERSION, "kind": "asr_benchmark", "run_id": run_id,
        "started_utc": started.isoformat(), "status": "running", "elapsed_seconds": None,
        "environment": environment(),
        "dataset": {"name": dataset.name, "language": dataset.language, "split": args.split,
                    "manifest_sha256": dataset.manifest_sha256,
                    "skipped_unverified": sorted(s.id for s in dataset.samples
                                                 if s.split == args.split and not s.verified),
                    "samples": [sample.describe() for sample in samples]},
        "normalization": {"version": NORMALIZATION_VERSION, "rules": list(NORMALIZATION_RULES)},
        "repeats": args.repeats, "configurations": [],
    }
    try:
        run_configurations(report, configs, models, samples, args.repeats, transcripts)
        complete = all(entry["summary"]["complete"] for entry in report["configurations"])
        report["status"] = "completed" if complete else "completed_with_errors"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        print("Przerwano. Zapisuję zebrane wyniki.", file=sys.stderr)
    report["elapsed_seconds"] = perf_counter() - begin
    (directory / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_tables(directory, report)
    print(directory)
    return directory, {"completed": 0, "interrupted": 130}.get(report["status"], 1)


if __name__ == "__main__":
    sys.exit(main()[1])
