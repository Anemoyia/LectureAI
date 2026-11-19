
from pathlib import Path

from video_processing import extract_audio
from transcription import transcribe_audio
from transcript_search import (
    load_transcript,
    get_segments_in_range,
    format_segments
)
from llm import ask_model, MODELS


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

        audio_path = output_dir / f"{video_path.stem}.wav"
        json_path = output_dir / f"{video_path.stem}.json"

        if json_path.exists():
            print("Transkrypcja juz istnieje.")
            reuse = input("Uzyc istniejacej? (t/n): ").lower()

            if reuse == "t":
                return json_path

        print("\nWyodrebnianie dzwieku...")
        extract_audio(video_path, audio_path)

        print("\nTworzenie transkrypcji...")
        transcribe_audio(audio_path, json_path)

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
                "Korzystaj z dostarczonej transkrypcji. "
                "Oddzielaj informacje z wykladu od "
                "wlasnych dodatkowych wyjasnien. "
                "Nie przypisuj wykladowcy informacji, "
                "ktorych nie ma w transkrypcji. "
                "Uwzgledniaj historie rozmowy."
            )
        },
        {
            "role": "user",
            "content": f"TRANSKRYPCJA:\n{context}"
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

        print("\nLectureAI generuje odpowiedz...\n")

        try:
            answer = ask_model(messages, model_name)
        except Exception as error:
            messages.pop()
            print(f"Blad modelu: {error}")
            continue

        print(f"LectureAI: {answer}\n")

        messages.append({
            "role": "assistant",
            "content": answer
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