# LectureAI

Lokalny asystent do pracy z polskojęzycznymi wykładami medycznymi. Streamlit pozwala dodawać MP4, tworzyć transkrypcje ze znacznikami czasu i wyszukiwać fragmenty. W Streamlit i CLI możesz zapytać model Ollama o wybrany przedział nagrania.

## Uruchomienie na Windows

Punktem odniesienia jest Python 3.12. Udostępnij `ffmpeg` w `PATH`. Wyszukiwanie semantyczne wymaga działającego Ollama z modelem `embeddinggemma`. Czat w CLI i Streamlit wymaga jednego z modeli wymienionych w `lectureai/llm.py`. Przy pierwszym użyciu faster-whisper może pobrać model `small`.

W katalogu repozytorium wykonaj w PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Aby użyć CLI, uruchom `.\.venv\Scripts\python.exe main.py`. Program zapisuje lokalne dane w katalogu `data/` repozytorium.

- [Architektura](docs/ARCHITECTURE.md)
- [Stan funkcji i weryfikacja](docs/STATUS.md)
- [Plan rozwoju](docs/ROADMAP.md)
- [Instrukcje współpracy](AGENTS.md)

## Testy i duże nagrania

Zależności testowe instaluje polecenie `python -m pip install -r requirements-dev.txt`. Uruchom testy przez `python -m pytest`. Do pomiaru czasu trwania pliku moduł wideo używa ffprobe. Duże MP4 można dodawać przez CLI bez przesyłania nagrania przez przeglądarkę. Limit uploadu Streamlit można ustawić opcją `--server.maxUploadSize` (MB), uwzględniając dostępną pamięć RAM.

Zmienne `LECTUREAI_DEVICE` i `LECTUREAI_COMPUTE_TYPE` sterują faster-whisper. Domyślne wartości to `cpu` i `int8`. Dla zgodnego środowiska CUDA można wybrać `cuda` i `float16`.

## Benchmark wyszukiwania

Uruchom `python -m benchmarks.benchmark_search`. [Protokół i format danych](docs/experiments/003_automated_retrieval.md) opisują przygotowanie pytań i interpretację raportów.
