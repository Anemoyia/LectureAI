# Strojenie wyszukiwania

Uruchom w katalogu repozytorium. Domyślnie używany jest syntetyczny przykład. Własny zbiór wskaż przez `--dataset data/evaluation/queries_v1.json`.

```powershell
python -m benchmarks.tune_retrieval
python -m benchmarks.benchmark_search --max-words 80 --overlap 1 --threshold .35 --k 5
python -m benchmarks.compare_runs ŚCIEŻKA_DO_GRID_JSON ŚCIEŻKA_DO_REPORT_JSON
```

Siatka obejmuje 4 długości (40/80/120/160), 3 overlapy (0/1/3), 4 progi (0,25/0,35/0,45/0,55) i 3 limity (1/3/5). Można nadpisać każdą listę, np. `--k 1 5`. Jedna macierz podobieństw i jeden ranking na podział wystarczają do oceny wszystkich progów i K. SQLite w data/evaluation przechowuje znormalizowane wektory według treści z prefiksem, modelu i jego digestu. Pomiar pojedynczego benchmarku obejmuje nowe kodowanie pytania; czas przygotowania zależy od stanu cache. Siatka raportuje czas całego eksperymentu, a pomiary latencji użytkowej wykonuje pojedynczy benchmark.

Wyniki są średnimi po pytaniach z dostępnym dowodem. Obok nadal raportujemy fałszywe trafienia na pytaniach bez odpowiedzi. Niech R oznacza sumę przedziałów wyników top K, G sumę przedziałów dowodów, a długość oznacza liczbę sekund. Przedziały nakładające się liczymy raz.

| Metryka | Definicja |
|---|---|
| Evidence coverage | Długość przecięcia R i G podzielona przez długość G. |
| Temporal precision | Długość przecięcia podzielona przez długość R. |
| Temporal IoU | Długość przecięcia podzielona przez długość unii. |
| Evidence Recall@K | Udział adnotacji pokrytych w co najmniej połowie przez połączone wyniki. |
| nDCG@K | Zysk chunku to najlepsze IoU z pojedynczym dowodem. Liniowy zysk dyskontujemy przez log2(pozycja+1). Idealny ranking powstaje ze wszystkich chunków tego podziału, przed progiem. |
| Redundancy | 1 minus długość R podzielona przez sumę długości zwróconych chunków przed scaleniem. |

Pusty wynik dla pytania z dowodem otrzymuje zera. Metryki czasowe mierzą lokalizację materiału. Trafność znaczeniową sprawdź ręcznie na błędach. Wynik siatki sortujemy według temporal IoU, następnie najmniejszego odsetka fałszywych trafień i najwyższego MRR. Przy pełnym remisie kolejność pochodzi z siatki. Zablokuj wybór na zbiorze rozwojowym i osobno uruchom go na odłożonym wykładzie.

## Kolejne kontrolowane eksperymenty

- Modele udostępniane przez lokalną Ollamę można porównać przez `--model`, `--query-prefix` i `--document-prefix`. Dla EmbeddingGemma obowiązują dotychczasowe szablony. Dla innych modeli domyślne prefiksy są puste. Zweryfikuj instrukcje modelu i zgodność backendu przed porównaniem. PolDense-68M/400M mogą wymagać osobnego adaptera dla wag i tokenizera. BGE-M3 i Qwen3-Embedding też wymagają przygotowania lokalnego modelu. Żaden wynik tych modeli nie jest jeszcze zarejestrowany.
- Parent–child: oceniaj precyzję lokalizacji na child, a pokrycie i długość kontekstu dla RAG osobno na parent. Utrzymaj ten sam budżet kontekstu.
- ASR: te same krótkie, ręcznie przepisane próbki i lista terminów referencyjnych. Porównaj small, medium, large-v3 i large-v3-turbo, następnie beam 1/3/5, VAD, initial prompt i obsługiwane typy obliczeń. Raportuj WER/CER, poprawnie rozpoznane terminy względem wszystkich oznaczonych wystąpień oraz czas na minutę audio. Zmiana modelu przez LECTUREAI_WHISPER_MODEL. Trzymaj odrębne zbiory strojenia i oceny.
- Dopiero po ustaleniu baseline porównuj kolejne etapy: normalizację pytań, BM25, RRF, reranking i MMR. Dla każdego pokaż przyrost jakości i koszt czasowy na tych samych etykietach.
