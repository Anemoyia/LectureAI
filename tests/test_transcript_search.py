import json

import pytest

from lectureai.transcript_search import (
    format_segments,
    get_segments_in_range,
    load_transcript,
    validate_segments,
)


@pytest.fixture
def transcript():
    return [
        {"start": 0.0, "end": 4.0, "text": "Wstęp do anatomii"},
        {"start": 4.0, "end": 9.5, "text": "Budowa serca"},
        {"start": 10.0, "end": 15.0, "text": "Krążenie krwi"},
    ]


def test_load_transcript_valid_json(tmp_path, transcript):
    path = tmp_path / "lecture.json"
    path.write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")

    assert load_transcript(path) == transcript


@pytest.mark.parametrize("data", [[], {"start": 0}, "not a list"])
def test_load_transcript_rejects_invalid_structure(tmp_path, data):
    path = tmp_path / "lecture.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_transcript(path)


def test_load_transcript_rejects_invalid_json(tmp_path):
    path = tmp_path / "lecture.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="nieprawidłowy JSON"):
        load_transcript(path)


@pytest.mark.parametrize(
    "segments",
    [
        [{"start": -1, "end": 2, "text": "tekst"}],
        [{"start": 3, "end": 2, "text": "tekst"}],
        [{"start": 0, "end": 2, "text": "  "}],
        [{"start": True, "end": 2, "text": "tekst"}],
        [{"start": float("nan"), "end": 2, "text": "tekst"}],
        [{"start": 0, "end": 2}],
        [
            {"start": 5, "end": 6, "text": "pierwszy"},
            {"start": 4, "end": 7, "text": "drugi"},
        ],
    ],
)
def test_validate_segments_rejects_invalid_data(segments):
    with pytest.raises(ValueError, match="nieprawidłowy segment"):
        validate_segments(segments, "lecture.json")


def test_get_segments_in_range_uses_overlap(transcript):
    assert get_segments_in_range(transcript, 4, 10) == [transcript[1]]


def test_format_segments(transcript):
    assert format_segments(transcript[:2]) == (
        "[0.0–4.0] Wstęp do anatomii\n"
        "[4.0–9.5] Budowa serca"
    )
