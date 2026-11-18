import json
from pathlib import Path


def load_transcript(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

def get_segments_in_range(transcript, start, end):
    result = []

    for segment in transcript:
        if segment["start"] < end and segment["end"] > start:
            result.append(segment)

    return result

if __name__ == "__main__":
    path = Path("data/output/transkrypcja.json")

    transcript = load_transcript(path)

    fragments = get_segments_in_range(
        transcript,
        start=4,
        end=11
    )

    for segment in fragments:
        print(
            f'[{segment["start"]:.1f}–{segment["end"]:.1f}] '
            f'{segment["text"]}'
        )

def format_segments(segments):
    lines = []

    for segment in segments:
        start = segment["start"]
        end = segment["end"]
        text = segment["text"]

        lines.append(f"[{start:.1f}–{end:.1f}] {text}")

    return "\n".join(lines)

if __name__ == "__main__":
    transcript = load_transcript("data/output/transkrypcja.json")

    fragments = get_segments_in_range(transcript, 4, 11)

    context = format_segments(fragments)

    print(context)