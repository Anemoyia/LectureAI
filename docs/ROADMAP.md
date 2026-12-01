# Plan rozwoju

1. **Potwierdzić instalację.** Utworzyć czyste środowisko Python 3.12, zainstalować pakiety z manifestu i uruchomić oba punkty wejścia.
2. **Sprawdzić podstawowy przepływ.** Użyć krótkiego syntetycznego MP4 i JSON-u. Sprawdzić transkrypcję, otwieranie wykładu, wyszukiwanie, przewijanie i czat. Dodać automatyczne testy walidacji danych, zakresów czasu i użycia indeksu.
3. **Zmierzyć trafność wyszukiwania.** Przygotować polskie zapytania i ręcznie wskazać właściwe fragmenty. Zmierzyć, ile razy właściwy fragment trafia do pierwszych pięciu wyników. Uwzględnić zapytania bez odpowiedzi przy doborze progu.
4. **Połączyć czat w Streamlit z wyszukiwaniem.** Przekazywać znalezione fragmenty do modelu, dołączać znaczniki czasu i obsłużyć brak odpowiedzi w materiale.
5. **Dodać notatki oraz analizę slajdów.** Powiązać notatki z fragmentami wykładu. Odczyt tekstu i obrazu ze slajdów sprawdzić w osobnym przepływie.
