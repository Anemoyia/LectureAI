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

## Konfiguracja transkrypcji

`LECTUREAI_WHISPER_MODEL` wybiera model (domyślnie `small`). Pozostałe parametry, takie jak beam size, VAD, prompt i liczba wątków, można podać w pliku JSON wskazanym przez `LECTUREAI_TRANSCRIPTION_CONFIG`:

```json
{"beam_size": 5, "vad_filter": true, "vad": {"min_silence_duration_ms": 1000}, "cpu_threads": 8}
```

```powershell
$env:LECTUREAI_TRANSCRIPTION_CONFIG = "data\transcription.json"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Pierwszeństwo: argumenty jawne w kodzie, zmienne `LECTUREAI_WHISPER_MODEL`, `LECTUREAI_DEVICE` i `LECTUREAI_COMPUTE_TYPE`, plik JSON, wartości domyślne. Pola opisuje `lectureai/transcription_config.py`. Po zmianie ustawień uruchom aplikację ponownie.

## Benchmark wyszukiwania

Uruchom `python -m benchmarks.benchmark_search`. [Protokół i format danych](docs/experiments/003_automated_retrieval.md) opisują przygotowanie pytań i interpretację raportów.

## Benchmark transkrypcji

`python -m benchmarks.benchmark_asr` mierzy WER, CER, rozpoznawanie terminologii i RTF na ręcznie zweryfikowanych próbkach. [Instrukcja przygotowania danych, metodologia i plan eksperymentów](docs/experiments/005_asr_benchmark.md).
