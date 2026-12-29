"""Wycina fragment nagrania do zbioru ASR i dopisuje niezweryfikowaną próbkę do manifestu.

Działa lokalnie. Nie zmienia nagrania źródłowego i nie nadpisuje istniejących plików.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys

from benchmarks.asr_dataset import DEFAULT_DATASET, MANIFEST_VERSION, SPLITS, DatasetError, _read_manifest
from lectureai.video_processing import run_tool


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Nagranie źródłowe, np. MP4")
    parser.add_argument("--id", required=True)
    parser.add_argument("--start", type=float, required=True, help="Początek fragmentu w sekundach")
    parser.add_argument("--duration", type=float, required=True, help="Długość fragmentu w sekundach")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--source", help="Identyfikator nagrania, domyślnie nazwa pliku")
    parser.add_argument("--tags", nargs="*", default=[])
    parser.add_argument("--no-speech", action="store_true", help="Fragment zawiera wyłącznie ciszę lub szum")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args(argv)
    if not args.recording.is_file():
        parser.error("Nie znaleziono nagrania.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.id):
        parser.error("id może zawierać tylko litery A-Z, cyfry, '_' i '-'.")
    if not (isfinite(args.start) and isfinite(args.duration) and args.start >= 0 and args.duration > 0):
        parser.error("Sprawdź start i duration.")

    manifest = {"version": MANIFEST_VERSION, "name": args.dataset.stem, "language": "pl", "samples": []}
    if args.dataset.exists():
        try:
            manifest, _ = _read_manifest(args.dataset)
        except DatasetError as error:
            parser.error(str(error))
    if any(str(item["id"]).casefold() == args.id.casefold() for item in manifest["samples"]):
        parser.error(f"Próbka {args.id} już istnieje w manifeście.")
    base = args.dataset.parent
    audio = base / "audio" / f"{args.id}.wav"
    reference = base / "references" / f"{args.id}.txt"
    if audio.exists() or (reference.exists() and not args.no_speech):
        parser.error(f"Pliki próbki {args.id} już istnieją.")

    audio.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Format jak w extract_audio(): mono WAV 16 kHz.
        run_tool(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                  "-ss", str(args.start), "-t", str(args.duration), "-i", str(args.recording),
                  "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio)],
                 capture_output=True, check=True)
    except subprocess.CalledProcessError as error:
        audio.unlink(missing_ok=True)
        print(f"Błąd ffmpeg: {(error.stderr or '').strip()}", file=sys.stderr)
        return 1

    sample = {"id": args.id, "audio": f"audio/{audio.name}", "reference_verified": False, "split": args.split,
              "source": args.source or args.recording.stem, "tags": args.tags}
    if args.no_speech:
        sample["no_speech"] = True
    else:
        reference.parent.mkdir(parents=True, exist_ok=True)
        reference.touch(exist_ok=False)
        sample.update(reference=f"references/{reference.name}", medical_terms=[])
    manifest["samples"].append(sample)
    temporary = args.dataset.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.dataset)
    print(f"Dodano {args.id}. Odsłuchaj {audio}.")
    print("Potwierdź brak mowy" if args.no_speech else f"Wpisz transkrypcję do {reference}, oznacz terminy",
          "i ustaw reference_verified: true w manifeście.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
