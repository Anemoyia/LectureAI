# Architektura

Streamlit (`app.py`) obsługuje bibliotekę, odtwarzacz, wyszukiwanie i czat o wybranym zakresie. CLI (`main.py`) przyjmuje MP4 lub istniejący JSON i przekazuje wybrany zakres transkrypcji do czatu Ollama.

| Moduł | Rola |
|---|---|
| `storage` | Ścieżki względem repozytorium, blokada na wykład, zapis MP4 i roboczy WAV. |
| `video_processing` | FFmpeg wyodrębnia mono WAV 16 kHz. Osobna funkcja używa ffprobe do pomiaru długości. |
| `transcription_config` | Typowana i walidowana konfiguracja modelu oraz inferencji wraz z kolejnością pierwszeństwa źródeł. |
| `transcription` | `load_whisper_model` ładuje model, `run_transcription` wykonuje inferencję w pamięci, a `transcribe_audio` publikuje JSON przez zastąpienie pliku docelowego. Postęp osiąga 1.0 dopiero po zapisie. |
| `transcript_search` | Waliduje JSON, wybiera segmenty zachodzące na zakres i je formatuje. Udostępnia też wyszukiwanie tekstowe i formatowanie czasu. |
| `semantic_search` | Grupuje segmenty, pobiera wektory z Ollama i oblicza podobieństwo kosinusowe przez NumPy. |
| `chat` | Wybiera zakres, przygotowuje kontekst i zapisuje zakończone tury w obu interfejsach. |
| `llm` | Strumieniuje odpowiedź z Ollama. |

MP4 w `data/input/` i JSON w `data/output/` mają tę samą nazwę bazową. Po dodaniu MP4 przez CLI nagranie pojawia się w bibliotece Streamlit. Segment JSON ma pola `start` i `end` w sekundach oraz `text`.

Indeks w `data/indexes/` zawiera segmenty, wektory i metadane. Metadane identyfikują treść transkrypcji, parametry podziału, wersję formatu i skrót modelu Ollama. Publikacja metadanych następuje po zapisaniu wektorów i fragmentów. Budowanie i ładowanie indeksu przez punkty wejścia jest objęte blokadą. Wyszukiwanie semantyczne działa w Streamlit, a do czatu CLI kontekst wybiera się ręcznie.

## Ewaluacja transkrypcji

Benchmark ASR wywołuje te same `load_whisper_model` i `run_transcription` co aplikacja, więc mierzy produkcyjną ścieżkę inferencji. Moduły aplikacji nie zależą od `benchmarks/`.

| Moduł | Rola |
|---|---|
| `asr_dataset` | Walidacja manifestu, próbek i podziału dev/test. |
| `asr_metrics` | Normalizacja, WER, CER i terminologia. |
| `benchmark_asr` | Konfiguracje eksperymentu, pomiar czasu i pamięci, `report.json`. |
| `asr_report` | CSV i wykresy PNG. |
| `compare_asr_runs` | Kontrola zgodności raportów i zestawienie kompromisów. |
| `prepare_asr_sample` | Wycięcie fragmentu nagrania i dopisanie próbki do manifestu. |
