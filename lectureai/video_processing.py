from math import isfinite
import subprocess
from pathlib import Path

def run_tool(args, **kwargs):
    try:
        return subprocess.run(args, encoding="utf-8", errors="replace", **kwargs)
    except FileNotFoundError as error:
        raise RuntimeError(f"Program {args[0]} jest niedostępny w PATH.") from error


def get_video_duration(video_path):
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wideo: {video_path}")
    try:
        result = run_tool(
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

        duration = float(result.stdout.strip())
        if not isfinite(duration) or duration < 0:
            raise ValueError
        return duration
    except (subprocess.CalledProcessError, ValueError) as error:
        raise RuntimeError(f"ffprobe nie odczytał czasu trwania pliku {video_path}.") from error


def extract_audio(video_path, output_path):
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Nie znaleziono pliku wideo: {video_path}"
        )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-y",
        "-i", str(video_path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_path),
    ]

    try:
        run_tool(
            command,
            capture_output=True,
            text=True,
            check=True
        )
    except subprocess.CalledProcessError as error:
        output_path.unlink(missing_ok=True)
        details = (error.stderr or "").strip()
        raise RuntimeError(
            f"Błąd ekstrakcji audio: {details or error}"
        ) from error