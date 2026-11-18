
from faster_whisper import WhisperModel
from pathlib import Path
import json

transcript = []

def transcribe_audio(audio_path, output_path):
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

    with open(output_path, "w", encoding="utf-8") as file:
        for segment in segments:
            start = segment.start
            text = segment.text.strip()

            transcript.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            })

            minutes = int(start // 60)
            seconds = int(start % 60)

        with open("data/output/transkrypcja.json", "w", encoding="utf-8") as f:
            json.dump(transcript, f, ensure_ascii=False, indent=4)
    print("Transkrypcja zakonczona!")


if __name__ == "__main__":
    audio = Path("data/output/test3.wav")
    output = Path("data/output/transkrypcja3.txt")

    transcribe_audio(audio, output)
