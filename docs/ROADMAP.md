# Plan rozwoju

1. **Potwierdzić instalację.** Utworzyć czyste środowisko Python 3.12, zainstalować pakiety z manifestu i uruchomić oba punkty wejścia.
2. **Sprawdzić podstawowy przepływ.** Użyć krótkiego syntetycznego MP4 i JSON-u. Sprawdzić transkrypcję, otwieranie wykładu, wyszukiwanie, przewijanie i czat. Dodać automatyczne testy walidacji danych, zakresów czasu i użycia indeksu.
3. **Zmierzyć trafność wyszukiwania.** Przygotować polskie zapytania i ręcznie wskazać właściwe fragmenty. Zmierzyć, ile razy właściwy fragment trafia do pierwszych pięciu wyników. Uwzględnić zapytania bez odpowiedzi przy doborze progu.
4. **Dodać notatki oraz analizę slajdów.** Powiązać notatki z fragmentami wykładu. Odczyt tekstu i obrazu ze slajdów sprawdzić w osobnym przepływie.
5. **BM25** Tokenizacja polskiego tekstu, ranking statystyczny, porównanie z embeddingami.
6. **Hybrid search** Łączenie rankingów, eksperymenty z parametrami i porównanie jakości.
7. **Własny model rerankingu** Publiczny zbiór danych, przygotowanie cech, uczenie modelu, ewaluacja.
8. **RAG** Automatyczne pobieranie kontekstu, odpowiedzi ze źródłami, klikalne znaczniki czasu.
