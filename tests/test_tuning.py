from types import SimpleNamespace
import numpy as np
import pytest
from benchmarks.metrics import temporal_scores
from benchmarks.retrieval_cache import VectorCache
from benchmarks.tune_retrieval import evaluate
from lectureai.semantic_search import create_chunks


def test_overlapping_evidence_and_duplicate_hits():
    hit = dict(start=0, end=20)
    row = dict(hits=[hit,hit], gold=[[0,5],[4,10]], ideal=[.3,.3])
    scores = temporal_scores(row,2)
    assert scores["temporal_precision"] == .5
    assert scores["temporal_iou"] == .5
    assert scores["evidence_coverage"] == scores["evidence_recall_at_k"] == 1
    assert scores["redundancy"] == .5
    assert scores["ndcg_at_k"] == pytest.approx(1)


def test_grid_thresholds_and_nested_segments():
    chunks = create_chunks([dict(start=0,end=20,text="a"), dict(start=1,end=3,text="b")])
    assert chunks[0]["end"] == 20
    rows = list(evaluate([dict(query="test", relevant_ranges=[[0,20]])],chunks,
                         np.array([[.4]]), [.35,.55], [1,3]))
    assert [r["temporal_iou"] for r in rows] == [1,1,0,0]
    assert rows[0]["ndcg_at_k"] == 1


def test_persistent_embedding_cache(tmp_path, monkeypatch):
    from benchmarks import retrieval_cache
    calls = []
    def embed(model, input):
        calls.extend(input)
        return SimpleNamespace(embeddings=[[1.,0.]] * len(input))
    monkeypatch.setattr(retrieval_cache,"embed",embed)
    monkeypatch.setattr(retrieval_cache.semantic,"embedding_model_digest",lambda model:"digest")
    for _ in range(2):
        cache = VectorCache(tmp_path / "vectors.sqlite","embeddinggemma")
        try:
            assert cache.queries(["q","q"]).shape == (2,2)
            cache.documents([dict(text="q")])
        finally:
            cache.close()
    assert len(calls) == 2
