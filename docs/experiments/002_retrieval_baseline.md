# Eksperyment 002 — Retrieval Baseline v1

Data: 2026-12-01. Status: pierwsza próba diagnostyczna na jednym rzeczywistym polskojęzycznym wykładzie; nie jest to reprezentatywny benchmark.

## Konfiguracja

- EmbeddingGemma, limit 80 słów, overlap 1 segment, threshold 0.35, top_k=5, wersja indeksu 4 (według dostarczonego kodu).
- 2512 segmentów, 152 chunki (przeliczone z JSON-u dostarczoną funkcją create_chunks).
- Wcześniej zgłoszony commit 9fb54a9; stan repozytorium i środowiska w momencie próby niezweryfikowany.
- 7 zapytań wyszukiwawczych, 5 z odpowiedzią i 2 bez odpowiedzi. Wyniki GUI podane ręcznie, score zaokrąglony do trzech miejsc.
- Trafność oceniono na podstawie treści odtworzonych chunków; nie zweryfikowano pełnej zgodności z nagraniem. Ocena binarna, bez zaliczania samego pokrewieństwa tematycznego.

## Wyniki wyszukiwania

| Metryka | Wynik |
|---|---:|
| Hit Rate@1 / @3 / @5 | 4/5 = 80% każde |
| MRR@5 | 0.80 |
| Precision@5 (stały mianownik K) | 9/25 = 36% |
| Mikroprecyzja zwróconych wyników dla zapytań z odpowiedzią | 9/16 = 56.25% |
| Mikroprecyzja zwróconych wyników łącznie | 9/17 = 52.94% |
| Odsetek zapytań bez odpowiedzi zwracających wynik | 1/2 = 50% |

Wyszukiwarka odnajduje niektóre specjalistyczne terminy mimo zniekształcenia przez ASR. Krótkie zapytanie może nie zwrócić wyniku, mimo obecności terminu; doprecyzowanie pomaga. W rankingu pojawiają się także tematycznie podobne, ale nieadekwatne fragmenty. Nie ustalono optymalnego progu. Brak pełnych etykiet trafności wszystkich chunków uniemożliwia obliczenie Recall@K. Nie wykonano pomiaru latencji wyszukiwania. Trzy zaplanowane zapytania wykorzystano tylko w czacie, nie w wyszukiwaniu. Wyszukiwanie tekstowe działa na segmentach, a semantyczne na chunkach, więc nie są jeszcze porównane na wspólnej jednostce.

## Czat o ręcznie wybranym zakresie (nie RAG)

| Model | Zwrócono odpowiedź / wykonane próby | Orientacyjny czas |
|---|---:|---|
| Gemma 3 4B | 3/3 | ok. 10 s |
| MedGemma 1.5 4B* | 3/3 | ok. minuty w dwóch próbach, jedna niezmierzona |
| Qwen 3.5 4B | 0/2 | ok. 90 s w pierwszej próbie, druga niezmierzona |

*Ostatni tag MedGemmy w zapisie użytkownika to medgemma3:4b; przyjęto roboczo medgemma1.5:4b (do potwierdzenia). Trzeciej próby Qwena nie wykonano.

MedGemma w dwóch przypadkach z dostępną odpowiedzią zachowała więcej kluczowych informacji niż Gemma. W przypadku bez odpowiedzi w wybranym kontekście MedGemma prawidłowo wskazała brak informacji, a Gemma po rozpoznaniu braku kontekstu dodała niepoparte nim przypuszczenia. Nie przeprowadzono niezależnej walidacji medycznej. Qwen dwukrotnie nie zwrócił końcowej odpowiedzi; przyczyna nieustalona. Do diagnostyki: done_reason, eval_count, długość pola thinking i content; sprawdzenie trybu thinking i budżetu generacji w oddzielnym eksperymencie.

Obserwowano dwa procesy llama-server.exe, każdy ok. 4 GB RAM, obciążenie CPU odpowiednio ok. 50% i 0% podczas generacji MedGemmy. To obserwacja chwilowa, nie pomiar szczytowy ani identyfikacja modeli w procesach.

## Dalsze kroki

1. Zachować prywatne szczegółowe dane w data/evaluation/ (poza Gitem). Raport zbiorczy można umieścić w docs/experiments/ po sprawdzeniu zasad udostępniania.
2. Uzupełnić trzy brakujące zapytania wyszukiwawcze. Nie mieszać oceny retrieval z oceną czatu.
3. Zautomatyzować zapis wyników i opóźnień; zatwierdzić etykiety, rozszerzyć próbę i wyodrębnić zbiór do końcowej oceny.
4. Zdiagnozować Qwena i porównać warianty na identycznych danych. Nie zmieniano kodu, parametrów ani modeli w trakcie tej analizy.

Źródła: lokalne wyniki ręczne (testy.txt), dostarczony zrzut kodu i transkrypcja. Raport nie zawiera treści wykładu, zapytań ani znaczników czasu poszczególnych wyników.
