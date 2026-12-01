from pathlib import Path
from shutil import copyfileobj

from filelock import Timeout

from lectureai.storage import hash_stream, lecture_lock, lecture_paths, process_video, save_video
from lectureai.chat import start_conversation, stream_answer
from lectureai.llm import MODELS
from lectureai.transcript_search import load_transcript


def prepare_transcript():
    print("\n========== WYKLADY ==========")
    print("1. Dodaj nowy wykład MP4")
    print("2. Otworz istniejącą transkrypcję")
    print("3. Wyjdź")

    choice = input("\nWybierz opcję: ").strip()

    if choice == "1":
        video_path = Path(
            input("Podaj ścieżkę do pliku MP4: ").strip().strip('"')
        )

        if not video_path.is_file():
            print("Nie znaleziono pliku!")
            return None

        if video_path.suffix.lower() != ".mp4":
            print("Wybierz plik MP4.")
            return None

        with video_path.open('rb') as source:
            saved_path, json_path = lecture_paths(video_path.name, hash_stream(source))
        regenerate = False
        if json_path.is_file():
            try:
                load_transcript(json_path)
            except (FileNotFoundError, ValueError):
                pass
            else:
                regenerate = input("Użyć istniejącej transkrypcji? (t/n): ").strip().lower() != "t"

        with lecture_lock(json_path):
            if not regenerate:
                try:
                    load_transcript(json_path)
                except (FileNotFoundError, ValueError):
                    regenerate = True
            if not saved_path.is_file():
                with video_path.open("rb") as source:
                    save_video(saved_path, lambda destination: copyfileobj(source, destination))
            if regenerate:
                process_video(saved_path, json_path)

        return json_path

    elif choice == "2":
        json_path = Path(
            input("Podaj ścieżkę do pliku JSON: ").strip().strip('"')
        )

        if not json_path.is_file():
            print("Nie znaleziono transkrypcji!")
            return None

        return json_path

    elif choice == "3":
        return None

    else:
        print("Nieprawidłowy wybor!")
        return None


def start_chat(transcript):
    print("\n========== MODELE AI ==========")

    for key, name in MODELS.items():
        print(f"{key}. {name}")

    choice = input("\nWybierz model: ").strip()

    if choice not in MODELS:
        print("Nieprawidłowy wybor!")
        return

    model_name = MODELS[choice]

    try:
        start = float(input("Początek fragmentu (sekundy): "))
        end = float(input("Koniec fragmentu (sekundy): "))
    except ValueError:
        print("Podaj poprawne liczby!")
        return

    try:
        messages = start_conversation(transcript, start, end, model_name)
    except ValueError as error:
        print(error)
        return

    print("\nMożesz zadawać pytania.")
    print("Wpisz 'exit', aby zakończyć.\n")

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

    print(f"\nWczytano transkrypcję: {json_path}")
    print(f"Liczba fragmentow: {len(transcript)}")

    start_chat(transcript)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nZakończono.")