import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from lectureai import chat, llm, semantic_search as search, storage, transcription, video_processing
from lectureai.transcript_search import format_time, search_text


def test_chat_context_and_trim(monkeypatch):
    segment = dict(start=1, end=2, text="syntetyczny fragment")
    messages = chat.start_conversation([segment], 0, 3)
    assert segment["text"] in messages[0]["content"]
    with pytest.raises(ValueError):
        chat.start_conversation([segment], 4, 6)
    messages.extend([dict(role="user", content="x" * 1000), dict(role="assistant", content="y")])
    monkeypatch.setattr(chat, "CHAT_INPUT_BUDGET", chat.message_size(messages[0]) + 100)
    monkeypatch.setattr(chat, "stream_model", lambda *args: iter(["wynik"]))
    assert list(chat.stream_answer(messages, "q", "test")) == ["wynik"]
    assert [m["content"] for m in messages[1:]] == ["q", "wynik"]


def test_broken_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "__file__", str(tmp_path / "lectureai/chat.py"))
    path = tmp_path / "models/test/tokenizer.json"
    path.parent.mkdir(parents=True)
    path.write_text("{", encoding="utf-8")
    assert chat.message_size({"content": "ą"}, "test") == 34


def test_text_and_time():
    segments = [dict(text="ŻÓŁĆ")]
    assert search_text(segments, "żółć") == segments
    assert not search_text(segments, " ")
    assert [format_time(i) for i in (-1, 62, 3661)] == ["00:00", "01:02", "01:01:01"]


def test_storage(tmp_path, monkeypatch):
    stream = io.BytesIO(b"abcdef")
    stream.seek(2)
    assert storage.hash_stream(stream) == hashlib.sha256(b"abcdef").hexdigest()[:12]
    assert stream.tell() == 2
    monkeypatch.setattr(storage, "INPUT_DIR", tmp_path)
    monkeypatch.setattr(storage, "OUTPUT_DIR", tmp_path)
    name = "a" * 99 + "_abc"
    short, _ = storage.lecture_paths(name, "hash")
    assert short.stem == "a" * 99 + "_hash"
    legacy = tmp_path / f"{name}_hash.mp4"
    storage.save_video(legacy, lambda f: f.write(b"synthetic"))
    assert storage.lecture_paths(name, "hash")[0] == legacy
    assert legacy.read_bytes() == b"synthetic"


def test_media_tools(tmp_path):
    media = tmp_path / "fake.mp4"
    with pytest.raises(FileNotFoundError):
        video_processing.get_video_duration(media)
    media.touch()
    with patch.object(video_processing, "run_tool", return_value=SimpleNamespace(stdout="1.25")):
        assert video_processing.get_video_duration(media) == 1.25
    with patch.object(video_processing, "run_tool", return_value=SimpleNamespace(stdout="N/A")):
        with pytest.raises(RuntimeError, match="ffprobe"):
            video_processing.get_video_duration(media)
    with patch.object(video_processing, "run_tool") as run:
        video_processing.extract_audio(media, tmp_path / "audio.wav")
        assert "16000" in run.call_args.args[0]


def test_transcription(tmp_path):
    audio = tmp_path / "fake.wav"
    audio.touch()
    model = Mock()
    model.transcribe.return_value = ([SimpleNamespace(start=0, end=2, text=" test ")],
                                     SimpleNamespace(duration=1))
    progress = []
    output = transcription.transcribe_audio(audio, tmp_path / "t.json", model, progress.append)
    assert json.loads(output.read_text(encoding="utf-8"))[0]["text"] == "test"
    assert progress == [transcription.MAX_PROGRESS_BEFORE_SAVE, 1]


def test_reasoning_stream_and_sync():
    def parts():
        yield "Pierwsze"
        yield "<th"
        yield "ink>hidden</think> drugie"
    result = llm.visible_parts(parts())
    assert next(result) == "Pierwsze"
    assert "".join(result) == " drugie"
    with patch.object(llm, "chat", return_value=SimpleNamespace(
        message=SimpleNamespace(content="<think>hidden</think>OK"))):
        assert llm.ask_model([], "qwen3.5:4b") == "OK"


def test_embedding_anomaly_and_digest():
    with patch.object(search, "embed", return_value=SimpleNamespace(embeddings=[[1]])):
        with pytest.raises(ValueError):
            search.get_embeddings(["a", "b"])
    with patch.object(search, "embed_query", return_value=[1]), patch.object(
        search, "embedding_model_digest", return_value="changed"
    ):
        with pytest.raises(RuntimeError):
            search.checked_query("q", "old")


def test_search_ranking():
    chunks = [dict(start=i, end=i+1, text=str(i)) for i in range(3)]
    vectors = np.array([[0, 1], [1, 0], [.8, .6]])
    with patch.object(search, "embedding_model_digest", return_value="digest"):
        found = search.search_transcript("q", chunks, ".", top_k=2,
                                         load_index=lambda _: (chunks, vectors),
                                         load_query=lambda *_: np.array([1., 0.]))
    assert [s["start"] for s in found] == [1, 2]
    assert len(search.semantic_search("q", chunks, vectors, threshold=.9, query_vector=[1, 0])) == 1
    with pytest.raises(ValueError):
        search.semantic_search("q", chunks, vectors, top_k=True)


def test_damaged_metadata(tmp_path):
    segments = [dict(start=0, end=1, text="test")]
    with patch.object(search, "get_embeddings", return_value=np.array([[1., 0.]])) as embed, patch.object(
        search, "embedding_model_digest", return_value="digest"
    ):
        search.get_or_create_index(segments, tmp_path)
        (tmp_path / "metadata.json").write_text("{", encoding="utf-8")
        search.get_or_create_index(segments, tmp_path)
        assert embed.call_count == 2
