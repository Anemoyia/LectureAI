import json
from pathlib import Path


def load_transcript(path):
    with open(Path(path), "r", encoding="utf-8") as file:
        return json.load(file)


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