# Stan projektu

Streamlit przechowuje indeks i embeddingi pytań w ograniczonej pamięci podręcznej oraz umożliwia ponowną transkrypcję z biblioteki. Qwen i MedGemma strumieniują treść odpowiedzi z pominięciem oznaczonych bloków rozumowania. Opcjonalny lokalny tokenizer modelu umieść w `models/<nazwa_tag>/tokenizer.json`, np. `models/medgemma1.5_4b/tokenizer.json`. Licznik dodaje rezerwę na szablon rozmowy. Bez zgodnego tokenizera aplikacja zachowuje ostrożne oszacowanie bajtowe.

| Funkcja | Ścieżka w kodzie | Test z nagraniem lub modelem |
|---|---|---|
| MP4, ekstrakcja WAV, polska transkrypcja i zapis JSON | CLI i Streamlit | Oczekuje |
| Biblioteka wykładów, odtwarzanie i przewijanie | Streamlit | Oczekuje |
| Wyszukiwanie tekstowe i semantyczne | Streamlit | Oczekuje |
| Rozmowa o wybranym zakresie wykładu | CLI i Streamlit | Oczekuje |

Próby z danymi syntetycznymi i atrapami potwierdziły walidację JSON, zapis nagrania z CLI do biblioteki i sprzątanie plików roboczych, ponowne użycie indeksu i przebudowę po zmianie skrótu modelu oraz odrzucanie niepoprawnego zakresu i ograniczanie historii czatu.

Czysta instalacja, odtwarzanie w przeglądarce, działanie FFmpeg i modeli oraz trafność na polskim słownictwie medycznym wymagają osobnej weryfikacji. Zapisuj wyniki przyszłych prób wraz z wersją środowiska, scenariuszem i rodzajem danych.

Analiza slajdów, generowanie notatek i czat w Streamlit wykorzystujący wyniki wyszukiwania są planowane.

Testy regresji w katalogu tests/ korzystają z pytest i danych syntetycznych. Manifest aplikacji opisuje zależności bezpośrednie, a requirements-dev.txt dodaje pytest.

1 grudnia 2026 r. uruchomiono 34 testy pytest z danymi syntetycznymi. Wszystkie przeszły. W osobnej próbie lokalny qwen3.5:4b przez stream_model zwrócił oczekiwane TEST. Ollama przesłała 99 porcji w polu thinking i jedną w content. Próba dotyczyła transportu odpowiedzi, a pełny czat o nagraniu w GUI nadal wymaga testu integracyjnego.

Benchmark wyszukiwania obsługuje wspólny zbiór fragmentów dla dopasowania tekstowego i EmbeddingGemma oraz eksport JSON, CSV i PNG. Zobacz docs/experiments/003_automated_retrieval.md.

Benchmark zawiera metryki czasowe, siatkę parametrów i porównanie raportów. Protokół: docs/experiments/004_retrieval_tuning.md.

## Transkrypcja i benchmark ASR (29 grudnia 2026 r.)

| Funkcja | Testy z atrapami | Model `small`, dane syntetyczne | Rzeczywiste wykłady |
|---|---|---|---|
| Konfiguracja transkrypcji i zapis JSON | Tak | Tak, krótkie MP4 z syntezatora mowy | Nie |
| Manifest, WER, CER, terminologia | Tak | Tak | Nie |
| Benchmark, raporty i porównanie | Tak | Tak, CPU INT8, beam 1 i 5, VAD wł. i wył. | Nie |
| Modele `medium`, `large-v3`, `large-v3-turbo` oraz CUDA | Tylko nazwy i obsługa błędów | Nie | Nie |

Próba syntetyczna potwierdza działanie narzędzi i nie mówi o jakości na wykładach. Do ewaluacji brakuje ręcznie zweryfikowanych referencji. Protokół: docs/experiments/005_asr_benchmark.md.
