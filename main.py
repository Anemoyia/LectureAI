from pathlib import Path
from video_processing import get_video_duration, extract_audio


def main():
    video_path = Path("data/input/test3.mp4")
    audio_path = Path("data/output/test3.wav")

    if not video_path.is_file():
        print("Nie znaleziono pliku:", video_path)
        return

    audio_path.parent.mkdir(parents=True, exist_ok=True)

    duration = get_video_duration(video_path)

    print(f"Dlugosc nagrania: {duration:.2f} sekund")

    extract_audio(video_path, audio_path)

    print("Zapisano dzwiek:", audio_path)


if __name__ == "__main__":
    main()
