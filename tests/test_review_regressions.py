from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from lectureai.chat import stream_answer
from lectureai.llm import stream_model
from lectureai.semantic_search import semantic_search, create_chunks
from lectureai.storage import process_video


def test_invalid_history_is_rejected():
    with pytest.raises(ValueError):
        list(stream_answer([{"role": "assistant", "content": "x"}], "q", "test"))


def test_custom_query_vector():
    chunks = [dict(start=0, end=1, text="x")]
    vectors = np.array([[1., 0.]])
    assert semantic_search("q", chunks, vectors, query_vector=[4., 0.])[0]["score"] == 1
    with pytest.raises(ValueError):
        semantic_search("q", chunks, vectors, top_k=-1)


def test_qwen_inline_markers():
    parts = [SimpleNamespace(message=SimpleNamespace(content=text)) for text in
             ["<thi", "nk>internal</think>", "answer"]]
    with patch("lectureai.llm.chat", return_value=parts):
        assert "".join(stream_model([], "qwen3.5:4b")) == "answer"


def test_chunk_extends_coverage():
    segments = [dict(start=i, end=i+1, text=text) for i, text in enumerate(["a","b c","d e"])]
    assert [c["end"] for c in create_chunks(segments, 3, 1)] == [2, 3]


def test_process_video_creates_parent(tmp_path):
    target = tmp_path / "nested" / "lecture.json"
    with patch("lectureai.storage.extract_audio"), patch("lectureai.storage.transcribe_audio"):
        process_video(tmp_path / "synthetic.mp4", target)
    assert target.parent.is_dir()


def test_index_rebuilt_for_changed_settings(tmp_path):
    from lectureai.semantic_search import get_or_create_index

    transcript = [dict(start=i, end=i+1, text="word") for i in range(3)]
    def embeddings(texts, progress=None):
        return np.ones((len(texts), 2), dtype=np.float32)

    with patch("lectureai.semantic_search.embedding_model_digest", return_value="digest"), patch(
        "lectureai.semantic_search.get_embeddings", side_effect=embeddings
    ) as embed:
        for words in (2, 2, 3):
            get_or_create_index(transcript, tmp_path, max_words=words, overlap_segments=0)
        assert embed.call_count == 2
