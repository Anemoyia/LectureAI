"""Syntetyczne audio i manifesty dla testów ASR."""
import json
import wave


def write_wav(path, seconds=1.0, value=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(int(value).to_bytes(2, "little", signed=True) * int(16000 * seconds))
    return path


def write_dataset(directory, change=None):
    write_wav(directory / "audio/a.wav", 1, 1)
    write_wav(directory / "audio/b.wav", 2, 2)
    write_wav(directory / "audio/c.wav", 1, 3)
    (directory / "references").mkdir(exist_ok=True)
    (directory / "references/a.txt").write_text("Nerw błędny unerwia serce.", encoding="utf-8")
    (directory / "references/c.txt").write_text("Próbka testowa.", encoding="utf-8")
    data = {
        "version": 1, "name": "syntetyczny", "language": "pl",
        "samples": [
            {"id": "a", "audio": "audio/a.wav", "reference": "references/a.txt", "reference_verified": True,
             "split": "dev", "source": "w1", "tags": ["medical"],
             "medical_terms": [{"text": "nerw błędny", "expected_count": 1}]},
            {"id": "b", "audio": "audio/b.wav", "no_speech": True, "reference_verified": True,
             "split": "dev", "source": "w1"},
            {"id": "c", "audio": "audio/c.wav", "reference": "references/c.txt", "reference_verified": True,
             "split": "test", "source": "w2"},
        ],
    }
    if change:
        change(data)
    path = directory / "dataset.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path
