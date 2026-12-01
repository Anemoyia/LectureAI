"""Shared paths and atomic media writes for both entry points."""

from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory

from filelock import FileLock

from lectureai.transcription import transcribe_audio
from lectureai.video_processing import extract_audio


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
INDEX_DIR = DATA_DIR / "indexes"


def lecture_paths(filename, file_hash):
    name = re.sub(r"[^\w-]+", "_", Path(filename).stem).strip("_")
    stem = f"{name or 'wyklad'}_{file_hash}"
    return INPUT_DIR / f"{stem}.mp4", OUTPUT_DIR / f"{stem}.json"


def lecture_lock(json_path):
    json_path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(json_path.with_suffix(".lock")), timeout=2)


def save_video(destination, write_video):
    destination.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            write_video(file)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def process_video(video_path, json_path, *, get_model=None, progress_callback=None, status=print):
    with TemporaryDirectory(dir=json_path.parent, prefix="audio-") as directory:
        audio_path = Path(directory) / "lecture.wav"
        status("Wyodrębnianie dźwięku...")
        extract_audio(video_path, audio_path)
        model = None
        if get_model is not None:
            status("Ładowanie modelu Whisper...")
            model = get_model()
        status("Transkrypcja nagrania...")
        transcribe_audio(audio_path, json_path, model=model, progress_callback=progress_callback)
