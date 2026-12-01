# LectureAI

Lokalny asystent do pracy z polskojęzycznymi wykładami medycznymi. Streamlit pozwala dodawać MP4, tworzyć transkrypcje ze znacznikami czasu i wyszukiwać fragmenty. W Streamlit i CLI możesz zapytać model Ollama o wybrany przedział nagrania.

## Uruchomienie na Windows

Punktem odniesienia jest Python 3.12. Udostępnij `ffmpeg` w `PATH`. Wyszukiwanie semantyczne wymaga działającego Ollama z modelem `embeddinggemma`. Czat CLI wymaga jednego z modeli wymienionych w `lectureai/llm.py`. Przy pierwszym użyciu faster-whisper może pobrać model `small`.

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
