import json
from pathlib import Path
from faster_whisper import WhisperModel


def load_whisper_model(model_size="small", device="cpu", compute_type="int8"):
    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type
    )


def transcribe_audio(audio_path, output_path, model=None, progress_callback=None):
    audio_path = Path(audio_path)
    output_path = Path(output_path)

    if not audio_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku audio: {audio_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if model is None:
        print("Ladowanie modelu Whisper...")
        model = load_whisper_model()

    print("Rozpoczynam transkrypcje...")

    segments, info = model.transcribe(
        str(audio_path),
        language="pl",
        beam_size=5,
        vad_filter=True
    )

    total_duration = info.duration or 0.0
    transcript = []

    for segment in segments:
        text = segment.text.strip()
        if text:
            transcript.append({
                "start": segment.start,
                "end": segment.end,
                "text": text
            })

        if progress_callback and total_duration > 0:
            progress_callback(min(segment.end / total_duration, 1.0))

    temp_path = output_path.with_suffix(".json.tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            transcript,
            file,
            ensure_ascii=False,
            indent=4
        )

    temp_path.replace(output_path)

    if progress_callback:
        progress_callback(1.0)

    print("Transkrypcja zakonczona!")
    return output_path


if __name__ == "__main__":
    transcribe_audio(
        "data/output/test3.wav",
        "data/output/transkrypcja.json"
    )