import hashlib
import re
from pathlib import Path

from lectureai.video_processing import extract_audio
from lectureai.transcription import transcribe_audio
from lectureai.transcript_search import (
    load_transcript,
    get_segments_in_range,
    format_segments
)
from lectureai.llm import stream_model, MODELS


def get_file_hash(file_path, chunk_size=1024 * 1024):
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as file:
        while chunk := file.read(chunk_size):
            sha256.update(chunk)
    return sha256.hexdigest()[:12]


def sanitize_stem(path):
    name = re.sub(r"[^\w-]+", "_", Path(path).stem).strip("_")
    return name or "wyklad"


def prepare_transcript():
    print("\n========== WYKLADY ==========")
    print("1. Dodaj nowy wyklad MP4")
    print("2. Otworz istniejaca transkrypcje")
    print("3. Wyjdz")

    choice = input("\nWybierz opcje: ").strip()

    if choice == "1":
        video_path = Path(
            input("Podaj sciezke do pliku MP4: ").strip().strip('"')
        )

        if not video_path.is_file():
            print("Nie znaleziono pliku!")
            return None

        output_dir = Path("data/output")
        output_dir.mkdir(parents=True, exist_ok=True)

        base_name = f"{sanitize_stem(video_path)}_{get_file_hash(video_path)}"
        audio_path = output_dir / f"{base_name}.wav"
        json_path = output_dir / f"{base_name}.json"

        if json_path.exists():
            print("Transkrypcja juz istnieje.")
            reuse = input("Uzyc istniejacej? (t/n): ").strip().lower()

            if reuse == "t":
                return json_path

        try:
            print("\nWyodrebnianie dzwieku...")
            extract_audio(video_path, audio_path)

            print("\nTworzenie transkrypcji...")
            transcribe_audio(audio_path, json_path)
        finally:
            audio_path.unlink(missing_ok=True)

        return json_path

    elif choice == "2":
        json_path = Path(
            input("Podaj sciezke do pliku JSON: ").strip().strip('"')
        )

        if not json_path.is_file():
            print("Nie znaleziono transkrypcji!")
            return None

        return json_path

    elif choice == "3":
        return None

    else:
        print("Nieprawidlowy wybor!")
        return None


def start_chat(transcript):
    print("\n========== MODELE AI ==========")

    for key, name in MODELS.items():
        print(f"{key}. {name}")

    choice = input("\nWybierz model: ").strip()

    if choice not in MODELS:
        print("Nieprawidlowy wybor!")
        return

    model_name = MODELS[choice]

    try:
        start = float(input("Poczatek fragmentu (sekundy): "))
        end = float(input("Koniec fragmentu (sekundy): "))
    except ValueError:
        print("Podaj poprawne liczby!")
        return

    if start < 0 or end <= start:
        print("Nieprawidlowy przedzial czasowy!")
        return

    fragments = get_segments_in_range(transcript, start, end)

    if not fragments:
        print("Brak wypowiedzi w wybranym przedziale.")
        return

    context = format_segments(fragments)

    print("\n=== FRAGMENTY PRZEKAZANE DO AI ===")
    print(context)
    print("================================\n")

    messages = [
        {
            "role": "system",
            "content": (
                "Jestes asystentem edukacyjnym. "
                "Odpowiadaj po polsku, jasno i zrozumiale. "
                "Korzystaj z ponizszej transkrypcji wykladu. "
                "Oddzielaj informacje z wykladu od wlasnych dodatkowych wyjasnien. "
                "Nie przypisuj wykladowcy informacji, ktorych nie ma w transkrypcji. "
                "Uwzgledniaj historie rozmowy.\n\n"
                f"TRANSKRYPCJA:\n{context}"
            )
        }
    ]

    print("\nMozesz zadawac pytania.")
    print("Wpisz 'exit', aby zakonczyc.\n")

    while True:
        question = input("Ty: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        messages.append({
            "role": "user",
            "content": question
        })

        print("\nModel: ", end="", flush=True)
        answer_parts = []

        try:
            for chunk in stream_model(messages, model_name):
                print(chunk, end="", flush=True)
                answer_parts.append(chunk)
            print("\n")
        except Exception as error:
            messages.pop()
            print(f"\nBlad modelu: {error}\n")
            continue

        messages.append({
            "role": "assistant",
            "content": "".join(answer_parts)
        })


def main():
    json_path = prepare_transcript()

    if json_path is None:
        return

    transcript = load_transcript(json_path)

    print(f"\nWczytano transkrypcje: {json_path}")
    print(f"Liczba fragmentow: {len(transcript)}")

    start_chat(transcript)


if __name__ == "__main__":
    main()