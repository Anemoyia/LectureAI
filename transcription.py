import json
from pathlib import Path
from faster_whisper import WhisperModel


def transcribe_audio(audio_path, output_path):
    audio_path = Path(audio_path)
    output_path = Path(output_path)

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Nie znaleziono pliku audio: {audio_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Ladowanie modelu Whisper...")

    model = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )

    print("Rozpoczynam transkrypcje...")

    segments, info = model.transcribe(
        str(audio_path),
        language="pl",
        beam_size=5
    )

    transcript = []

    for segment in segments:
        transcript.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip()
        })

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            transcript,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("Transkrypcja zakonczona!")

    return output_path


if __name__ == "__main__":
    transcribe_audio(
        "data/output/test3.wav",
        "data/output/transkrypcja.json"
    )
