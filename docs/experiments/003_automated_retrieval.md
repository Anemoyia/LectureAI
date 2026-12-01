# Automatyczny benchmark wyszukiwania

Uruchom w katalogu LectureAI:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_search
```

Domyślny zestaw w `benchmarks/example/queries_v1.json` zawiera osiem syntetycznych zapytań i odwołanie do przykładowej transkrypcji. Dwie metody korzystają z identycznych fragmentów. Wyszukiwanie tekstowe dopasowuje podciąg i zachowuje kolejność chronologiczną. EmbeddingGemma sortuje według podobieństwa i stosuje próg. W GUI metoda tekstowa operuje na segmentach, więc benchmark mierzy wariant ze wspólną jednostką oceny.

## Własny zestaw w data/evaluation

Skopiuj przykładowy JSON do `data/evaluation/queries_v1.json`. Pole `transcript` to ścieżka do JSON-u z segmentami względem pliku pytań, np. `../output/nazwa_wykladu.json`. W każdym zapytaniu ustaw unikalne `id`, treść `query` oraz `relevant_ranges`, czyli listę par [początek, koniec] w sekundach. Oznacz przedziały zawierające dowód odpowiedzi. Pusta lista oznacza potwierdzony brak odpowiedzi. Pytanie czekające na ocenę pomiń. Czas wyniku GUI wskazuje początek zwróconego fragmentu i wymaga niezależnej oceny przed użyciem jako etykieta.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_search --dataset data/evaluation/queries_v1.json --k 5 --max-words 80 --overlap 1 --threshold 0.35
```

Flaga `--methods text` uruchamia próbę bez serwera Ollama. Przy metodzie `embeddinggemma` potrzebne są lokalny serwer i zainstalowany model. Raporty mogą zawierać treści pytań i fragmentów prywatnych wykładów. Domyślne miejsce zapisu to ignorowany przez Git podkatalog `data/evaluation/runs/`. Każde uruchomienie tworzy osobny katalog.

## Interpretacja wyników

Fragment uzyskuje etykietę trafnego, jeśli obejmuje co najmniej połowę dowolnego oczekiwanego przedziału. Oznaczaj najkrótszy samodzielny dowód odpowiedzi. Bardzo długie chunki mają przewagę w takim kryterium, dlatego przed wyborem konfiguracji obejrzyj treść i długość trafień. Kilka nakładających się trafnych chunków może zwiększać Precision.

- Hit Rate@K to udział pytań z odpowiedzią, dla których wystąpiło trafienie w pierwszych K wynikach.
- MRR@K uśrednia odwrotność pozycji pierwszego trafienia. Brak trafienia daje zero.
- Precision@K uśrednia liczbę trafnych fragmentów podzieloną przez stałe K, również przy krótkiej liście wyników.
- Dla pytań bez odpowiedzi raport podaje odsetek zapytań, które zwróciły co najmniej jeden wynik. Brak odpowiedniej grupy oznaczany jest w JSON jako null.
- Latencja w milisekundach obejmuje wyszukanie jednego pytania, w tym obliczenie embeddingu pytania. Raport zawiera medianę i p95 metodą najbliższej rangi. Osobny czas przygotowania obejmuje podział tekstu lub przygotowanie wektorów dokumentów z uwzględnieniem trwałego cache. Przy małej próbie p95 jest bliski maksimum. Stan załadowania modelu w Ollama może wpływać na czas.

`report.json` zawiera wyniki w kolejności rankingu, przedziały, oceny, parametry, skróty danych i identyfikator modelu. Pliki `summary.csv` i `queries.csv` służą do porównań, a `quality.png` przedstawia trzy metryki jakości.

## Kolejne eksperymenty

Zachowaj ustawienia 80/1/0,35/5 jako punkt odniesienia. Na stałym zbiorze rozwojowym porównaj podział i overlap, potem próg i K. Powtórz pomiar czasu w takich samych warunkach obciążenia. Wybrany wariant oceń na odłożonym wykładzie. BM25 i wyszukiwanie hybrydowe można dołączyć jako kolejne metody w funkcji `prepare`, z tym samym formatem wyniku i liczeniem metryk.

Strojenie: [protokół 004](004_retrieval_tuning.md).
