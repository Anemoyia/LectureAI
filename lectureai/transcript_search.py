import json
from math import isfinite
from pathlib import Path


def load_transcript(path):
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as file:
            transcript = json.load(file)
    except ValueError as error:
        raise ValueError(f"{path.name}: nieprawidłowy JSON lub kodowanie") from error

    if not isinstance(transcript, list):
        raise ValueError(f"{path.name}: oczekiwano listy segmentów")
    validate_segments(transcript, path.name)
    return transcript


def validate_segments(transcript, name):
    if not transcript:
        raise ValueError(f"{name}: transkrypcja jest pusta")
    previous_start = 0
    for number, segment in enumerate(transcript, start=1):
        try:
            start, end = segment["start"], segment["end"]
            valid = (
                isinstance(segment["text"], str)
                and segment["text"].strip()
                and type(start) in (int, float)
                and type(end) in (int, float)
                and isfinite(start)
                and isfinite(end)
                and previous_start <= start <= end
            )
        except (KeyError, TypeError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"{name}: nieprawidłowy segment lub kolejność, nr {number}")
        previous_start = start


def get_segments_in_range(transcript, start, end):
    return [
        segment for segment in transcript
        if segment["start"] < end and segment["end"] > start
    ]


def format_segments(segments):
    return "\n".join(
        f'[{segment["start"]:.1f}–{segment["end"]:.1f}] {segment["text"]}'
        for segment in segments
    )

def format_time(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def search_text(transcript, query):
    needle = query.strip().casefold()
    return [s for s in transcript if needle and needle in s["text"].casefold()]
