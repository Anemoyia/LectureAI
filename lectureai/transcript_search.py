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
    for number, segment in enumerate(transcript, start=1):
        try:
            start, end = segment["start"], segment["end"]
            valid = (
                isinstance(segment["text"], str)
                and type(start) in (int, float)
                and type(end) in (int, float)
                and isfinite(start)
                and isfinite(end)
                and 0 <= start <= end
            )
        except (KeyError, TypeError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"{path.name}: nieprawidłowy segment nr {number}")
    return transcript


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


if __name__ == "__main__":
    transcript = load_transcript("data/output/transkrypcja.json")
    fragments = get_segments_in_range(transcript, start=4, end=11)
    print(format_segments(fragments))