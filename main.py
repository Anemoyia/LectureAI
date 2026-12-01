import hashlib
from pathlib import Path
from shutil import copyfileobj

from filelock import Timeout

from lectureai.storage import lecture_lock, lecture_paths, process_video, save_video
from lectureai.chat import start_conversation, stream_answer
from lectureai.llm import MODELS
from lectureai.transcript_search import load_transcript


def get_file_hash(file_path, chunk_size=1024 * 1024):
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as file:
        while chunk := file.read(chunk_size):
            sha256.update(chunk)
    return sha256.hexdigest()[:12]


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

        if video_path.suffix.lower() != ".mp4":
            print("Wybierz plik MP4.")
            return None

        saved_path, json_path = lecture_paths(video_path.name, get_file_hash(video_path))
        with lecture_lock(json_path):
            reuse = False
            if json_path.is_file():
                try:
                    load_transcript(json_path)
                except ValueError as error:
                    print(f"{error}. Transkrypcja zostanie utworzona ponownie.")
                else:
                    reuse = input("Użyć istniejącej transkrypcji? (t/n): ").strip().lower() == "t"

            if not reuse:
                process_video(video_path, json_path)
            if not saved_path.is_file():
                with video_path.open("rb") as source:
                    save_video(saved_path, lambda destination: copyfileobj(source, destination))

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

    try:
        messages = start_conversation(transcript, start, end, model_name)
    except ValueError as error:
        print(error)
        return

    print("\nMozesz zadawac pytania.")
    print("Wpisz 'exit', aby zakonczyc.\n")

    while True:
        question = input("Ty: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            print("\nModel: ", end="", flush=True)
            for part in stream_answer(messages, question, model_name):
                print(part, end="", flush=True)
            print()
        except Exception as error:
            print(f"\nBłąd rozmowy: {error}")


def main():
    try:
        json_path = prepare_transcript()
        if json_path is None:
            return
        transcript = load_transcript(json_path)
    except Timeout:
        print("Ten wykład jest teraz przetwarzany. Spróbuj ponownie za chwilę.")
        return
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Błąd przygotowania wykładu: {error}")
        return

    print(f"\nWczytano transkrypcje: {json_path}")
    print(f"Liczba fragmentow: {len(transcript)}")

    start_chat(transcript)


if __name__ == "__main__":
    main()