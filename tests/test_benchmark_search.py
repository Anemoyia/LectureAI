import csv
import json
from unittest.mock import patch

import pytest

from benchmarks.benchmark_search import EXAMPLE, load_dataset, main
from benchmarks.metrics import relevant, summarize


def test_metrics_with_abstention_and_missing_ranks():
    rows = [{"hits": [{"relevant": False}, {"relevant": True}], "answerable": True, "latency_ms": 3},
            {"hits": [], "answerable": True, "latency_ms": 1},
            {"hits": [{"relevant": False}], "answerable": False, "latency_ms": 2}]
    scores = summarize(rows, 5)
    assert scores["hit_rate_at_k"] == .5
    assert scores["mrr_at_k"] == .25
    assert scores["precision_at_k"] == .1
    assert scores["false_positive_rate"] == 1
    assert scores["latency_median_ms"] == 2
    assert scores["latency_p95_ms"] == 3


def test_time_relevance():
    assert relevant({"start": 2, "end": 4}, [[0, 4]])
    assert not relevant({"start": 4, "end": 8}, [[0, 4]])


def test_text_run(tmp_path):
    with patch("lectureai.semantic_search.embedding_model_digest", side_effect=AssertionError):
        path = main(["--methods", "text", "--output", str(tmp_path)])
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["text"]["queries"] == 8
    assert len(report["results"]) == 8
    with (path / "queries.csv").open(encoding="utf-8-sig") as file:
        assert len(list(csv.DictReader(file))) == 8
    assert (path / "quality.png").read_bytes().startswith(b"\x89PNG")


def test_invalid_annotations(tmp_path):
    spec = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    spec["transcript"] = str(EXAMPLE.parent / "transcript.json")
    spec["queries"][0]["relevant_ranges"] = [[4, 3]]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(path)
