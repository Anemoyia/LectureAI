import subprocess
from pathlib import Path

def get_video_duration(video_path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path)
        ],
        capture_output=True,
        text=True,
        check=True
    )

    return float(result.stdout.strip())

def extract_audio(video_path, output_path):
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wideo: {video_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", str(video_path),
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                str(output_path)
            ],
            capture_output=True,
            text=True,
            check=True
        )
    except subprocess.CalledProcessError as error:
        details = error.stderr.strip() or str(error)
        raise RuntimeError(f"Blad ffmpeg podczas wyodrebniania audio: {details}") from error