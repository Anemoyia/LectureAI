# Stan projektu

| Funkcja | Ścieżka w kodzie | Test z nagraniem lub modelem |
|---|---|---|
| MP4, ekstrakcja WAV, polska transkrypcja i zapis JSON | CLI i Streamlit | Oczekuje |
| Biblioteka wykładów, odtwarzanie i przewijanie | Streamlit | Oczekuje |
| Wyszukiwanie tekstowe i semantyczne | Streamlit | Oczekuje |
| Rozmowa o wybranym zakresie wykładu | CLI i Streamlit | Oczekuje |

Po poprawkach parser Python 3.12 sprawdził dziewięć plików. Próby z danymi syntetycznymi i atrapami potwierdziły walidację JSON, zapis nagrania z CLI do biblioteki i sprzątanie plików roboczych, ponowne użycie indeksu i przebudowę po zmianie skrótu modelu oraz odrzucanie niepoprawnego zakresu i ograniczanie historii czatu.

Czysta instalacja, odtwarzanie w przeglądarce, działanie FFmpeg i modeli oraz trafność na polskim słownictwie medycznym wymagają osobnej weryfikacji. Zapisuj wyniki przyszłych prób wraz z wersją środowiska, scenariuszem i rodzajem danych.

Analiza slajdów, generowanie notatek i czat w Streamlit wykorzystujący wyniki wyszukiwania są planowane.
