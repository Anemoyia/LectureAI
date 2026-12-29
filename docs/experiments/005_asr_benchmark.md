# Eksperyment 005: benchmark transkrypcji (ASR)

Status narzędzi (29 grudnia 2026 r.): zaimplementowane, objęte testami z atrapami i sprawdzone z modelem `small` na mowie z syntezatora. **Nie wykonano jeszcze żadnej ewaluacji na rzeczywistych wykładach**, więc nie ma podstaw do wniosków o jakości Whispera ani do zmiany domyślnego modelu.

## Szybki start

Polecenia uruchamiaj w katalogu repozytorium.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m benchmarks.asr_dataset
.\.venv\Scripts\python.exe -m benchmarks.benchmark_asr
```

Drugie polecenie waliduje `data/evaluation/asr/dataset_v1.json`, trzecie uruchamia baseline na zbiorze `dev`. Pełna postać baseline:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_asr --dataset data/evaluation/asr/dataset_v1.json --models small --device cpu --compute-type int8 --beam-size 5 --vad on --split dev --repeats 3
```

## Przygotowanie danych

Na pierwszą próbę wystarczy 3–5 fragmentów po 20–60 sekund. Docelowo zbierz 20–30 fragmentów z różnych wykładów, obejmujących wyraźną, szybką i niewyraźną mowę, terminologię medyczną, terminy łacińskie, liczby z jednostkami, szum oraz ciszę i przerwy.

1. Wytnij fragment. Skrypt działa lokalnie, nie zmienia nagrania źródłowego i nie nadpisuje istniejących plików. Czas podaj w sekundach.

   ```powershell
   .\.venv\Scripts\python.exe -m benchmarks.prepare_asr_sample "data\input\nazwa_wykladu.mp4" --id sample_001 --start 600 --duration 40 --split dev --tags medical fast_speech
   ```

   Powstają `audio/sample_001.wav`, pusty `references/sample_001.txt` i wpis w manifeście. Fragment bez mowy dodaj z opcją `--no-speech`.
2. Odsłuchaj WAV i wpisz transkrypcję ze słuchu do pliku TXT (UTF-8).
3. Oznacz terminy w `medical_terms`.
4. Odsłuchaj drugi raz, porównując z tekstem. Dopiero wtedy ustaw `"reference_verified": true`.
5. Uruchom `python -m benchmarks.asr_dataset` i usuń zgłoszone problemy.

Istniejące audio można wskazać bez kopiowania, np. `"audio": "../../output/test3.wav"`. Ścieżki względne liczone są od katalogu manifestu.

### Zasady pisania referencji

- Zapisuj to, co wykładowca **faktycznie powiedział**. Zachowaj powtórzenia, urwane zdania, błędy językowe i merytoryczne oraz przejęzyczenia. Nie wygładzaj stylu i nie poprawiaj medycyny.
- Wyraźnie wypowiedziane „yyy” i „eee” pomijaj konsekwentnie we wszystkich próbkach. Whisper zwykle ich nie zapisuje, a decyzja musi być jednakowa.
- Liczby zapisuj cyframi („5 mg”, „36,6”, „120/80”). Normalizacja nie zamienia „pięć” na „5”, więc niekonsekwencja zawyża WER.
- Skróty zapisuj tak, jak je wypowiedziano: „EKG” jako `EKG`, a „na przykład” jako `na przykład`.
- Interpunkcja i wielkość liter nie wpływają na wynik.
- Nie poprawiaj gotowej transkrypcji Whispera. Łatwo przeoczyć jej błędy, a referencja zbliża się wtedy do ocenianego modelu i zaniża WER.
- Fragmentu, którego nie da się zrozumieć, nie zgaduj. Wybierz inny zakres.

### Podział `dev` i `test`

`dev` służy do porównywania ustawień, `test` do jednej oceny końcowej. Fragmenty tego samego nagrania trzymaj w jednym zbiorze. Pole `source` identyfikuje nagranie i pozwala walidatorowi ostrzec przed takim przeciekiem.

Nagrania, referencje i raporty leżą w `data/`, ignorowanym przez Git. `transcripts/` zawiera treść wypowiedzi, a `report.json` i `terms.csv` nazwy terminów. Przy opcji `--output` poza `data/` sam zadbaj o to, by pliki nie trafiły do repozytorium.

## Format manifestu v1

Przykład: [asr_dataset.example.json](../../benchmarks/example/asr_dataset.example.json).

| Pole próbki | Znaczenie |
|---|---|
| `id` | Unikalny identyfikator z liter A-Z, cyfr, `_` i `-`, bez rozróżniania wielkości liter. |
| `audio` | Ścieżka do pliku audio. |
| `reference` | Ścieżka do referencji UTF-8. Pomijana przy `no_speech`. |
| `reference_verified` | `true` po ręcznym sprawdzeniu, dla ciszy po odsłuchaniu. |
| `split` | `dev` albo `test`. |
| `tags` | Lista kategorii. |
| `medical_terms` | Lista: `text`, `expected_count` i opcjonalne `forms`. |
| `no_speech` | `true` dla świadomie oznaczonej próbki bez mowy. |
| `source` | Identyfikator nagrania źródłowego. |
| `notes` | Dowolna uwaga, pomijana przez program. |

Względem pierwotnej propozycji doszły trzy pola. `no_speech` odróżnia ciszę od pustego pliku, `source` pozwala wykryć przeciek, a `forms` grupuje odmiany jednego terminu:

```json
{"text": "nerw błędny", "forms": ["nerw błędny", "nerwu błędnego"], "expected_count": 2}
```

`forms` wymienia formy obecne w referencji. Gdy pole jest obecne, `text` jest tylko nazwą grupy. `expected_count` to łączna liczba wystąpień i musi zgadzać się z referencją, co wykrywa literówki.

Walidator zgłasza wszystkie błędy naraz. Identyczne audio w `dev` i `test` jest błędem. Wykrywa je SHA-256 pliku, więc to samo nagranie zapisane w innym formacie nie zostanie rozpoznane. Benchmark odmawia startu, gdy wybrany zbiór ma niezweryfikowane referencje. `--skip-unverified` pomija takie próbki i zapisuje ich listę w raporcie.

## Normalizacja `pl-asr-1`

Ta sama funkcja (`normalize` w `benchmarks/asr_metrics.py`) przetwarza referencję i hipotezę.

| Element | Reguła | Przykład |
|---|---|---|
| Unicode, wielkość liter | NFC, małe litery, polskie znaki zachowane | `Żółć` → `żółć` |
| Interpunkcja, łącznik w wyrazie | zamiana na spację | `przedsionkowo-komorowy` → `przedsionkowo komorowy` |
| Apostrof | usunięcie | `Parkinson'a` → `parkinsona` |
| Liczby dziesiętne | przecinek na kropkę | `36,6` → `36.6` |
| Zakresy, minus | ujednolicona kreska | `5–10` → `5-10` |
| Jednostki, `%`, `°` | oddzielone od liczby | `5mg` → `5 mg` |
| Ukośnik między znakami | zachowany | `120/80`, `mg/dl` |
| Znak mikro | grecka litera mi | `µg` → `μg` |
| Symbole `+ < > = ±`, wykładniki | zachowane | `Na+` → `na+`, `10⁶` |
| Liczby słowne, skróty, negacje, fleksja | bez zmian | `pięć` ≠ `5`, `np.` → `np` |

Przecinek między cyframi bez spacji zawsze oznacza ułamek, więc wyliczenie zapisuj jako `1, 2, 3`. Zmiana reguł wymaga nowej wartości `NORMALIZATION_VERSION`, co blokuje porównywanie z dawnymi raportami.

## Metryki

- **WER** = (S + D + I) / N, gdzie S to podstawienia, D pominięcia, I wstawienia, a N liczba słów referencji. Może przekroczyć 100%. Wyrównanie oblicza `jiwer`.
- **CER**: ten sam wzór dla znaków, ze spacjami. Niski CER przy wysokim WER wskazuje drobne błędy, np. końcówki fleksyjne.
- **Terminologia** (`term_recall`): odsetek oznaczonych wystąpień, których wszystkie słowa są w wyrównaniu zgodne i sąsiadują w hipotezie. Nadmiarowe powtórzenia nie zaliczają innych wystąpień. Nie ma dopasowania przybliżonego. `hypothesis_count` w `terms.csv` to liczba wszystkich wystąpień terminu w hipotezie. Wartość większa od `expected` sugeruje terminy dopisane, np. pod wpływem promptu.
- **Agregacja**: główny WER i CER to suma błędów podzielona przez sumę długości referencji. Średnia i mediana próbek są pomocnicze, bo krótka próbka waży w nich tyle co długa.
- **Próbki bez mowy** nie wchodzą do WER ani CER. Raport podaje dla nich `no_speech_hypothesis_words`, czyli liczbę słów wygenerowanych mimo ciszy.
- **RTF** = czas transkrypcji / długość nagrania. RTF 0,2 oznacza 12 sekund pracy na minutę audio. Przy `--repeats` używana jest mediana powtórzeń, a jakość liczona jest z pierwszego. `identical_repeats` informuje, czy teksty były jednakowe.

Czas transkrypcji obejmuje dekodowanie pliku, VAD i pełne przejście przez leniwy generator faster-whisper. Ładowanie modelu (`load_seconds`) i pobieranie (`download_seconds`) mierzone są osobno. Ekstrakcja z MP4 odbywa się wcześniej i nie wchodzi do pomiaru.

`peak_rss_mb` to przybliżenie: pamięć RAM procesu próbkowana co 50 ms. Nie obejmuje VRAM. Pamięć po poprzednim modelu może nie wrócić do systemu, więc do rzetelnego porównania pamięci uruchom każdy model osobno i zestaw raporty.

## Raporty

Każde uruchomienie tworzy `data/evaluation/asr/runs/<czas>-<id>/`:

- `report.json`: środowisko, commit, konfiguracja, rewizja modelu, SHA-256 danych, wyniki i błędy,
- `summary.csv`, `samples.csv`, `terms.csv`: konfiguracje, próbki i terminy,
- `quality.png`, `performance.png`: WER, CER i terminologia oraz RTF i zależność jakości od czasu,
- `transcripts/`: oryginalne segmenty i tekst po normalizacji.

`status` przyjmuje wartości `completed`, `completed_with_errors` albo `interrupted`. Katalog bez `report.json` oznacza gwałtownie zabity proces. Jeśli choć jedna próbka zawiedzie, metryki zbiorcze konfiguracji są niedostępne, bo pominięcie trudnej próbki zawyżałoby jej wynik. Wyniki udanych próbek pozostają w raporcie.

Na Windows CTranslate2 raportuje `int8` na CPU jako `int8_float32` (`effective_compute_type`). To ten sam wariant: wagi INT8, pozostałe obliczenia FLOAT32.

CSV używa przecinka i UTF-8 z BOM. W Pandas wystarczy `pd.read_csv(...)`. W Excelu z polskimi ustawieniami wybierz Dane → Z pliku tekstowego/CSV, ponieważ dwuklik oczekuje średnika.

## Porównywanie uruchomień

```powershell
.\.venv\Scripts\python.exe -m benchmarks.compare_asr_runs data\evaluation\asr\runs\KATALOG_1 data\evaluation\asr\runs\KATALOG_2 --output data\evaluation\asr\porownanie.csv
```

Program odmawia porównania, gdy różnią się próbki, audio, referencje, oznaczenia terminów, `split` lub normalizacja. Inny sprzęt dopuszcza porównanie jakości, a różnice wydajności są wtedy pomijane. W nawiasach podane są różnice względem pierwszej konfiguracji.

Kolumna „Zdominowana przez” wskazuje konfiguracje nie gorsze w żadnej metryce i lepsze w co najmniej jednej. Pozostałe są kompromisami, które wymagają Twojej decyzji. Bardzo małe różnice czasu lub pamięci mogą być szumem.

## Plan eksperymentów

Zmieniaj jeden parametr naraz. CLI odrzuca kilka list wartości jednocześnie, a nietypowe zestawy opisuje plik `--config`. Modeli spoza lokalnego cache program nie pobierze bez `--allow-download`. Pobranie całej czwórki to kilka gigabajtów.

**A. Baseline.** Polecenie z początku dokumentu. Zachowaj raport jako punkt odniesienia.

**B. Modele.** Najpierw zmierz czas na kilku próbkach, bo duże modele na CPU mogą działać wolniej niż czas rzeczywisty.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_asr --models small medium large-v3 large-v3-turbo --allow-download
```

**C. Beam size** dla modelu wybranego w B:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_asr --models small --beam-size 1 3 5 --repeats 3
```

**D. VAD.** Zbiór musi zawierać próbki `no_speech` i przerwy. Obejrzyj `no_speech_hypothesis_words` oraz pominięcia (D) w niewyraźnych fragmentach.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_asr --vad on off --repeats 3
```

**E. Kontekst dziedzinowy.** Prompt ma być ogólny. Nie wpisuj do niego referencji ani terminów wypisanych z próbek, zwłaszcza z `test`.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_asr --config benchmarks/example/asr_experiment_prompt.example.json
```

**F. Ocena końcowa.** Po zamknięciu wyboru na `dev` uruchom raz wybraną konfigurację i baseline z `--split test`. Jeśli wynik testu wpłynie na ustawienia, zbiór przestaje być niezależny i potrzebne są nowe nagrania.

## Ograniczenia

- Przy kilku próbkach różnice kilku punktów procentowych mogą być przypadkowe. Program nie oblicza przedziałów ufności.
- WER traktuje jednakowo pomyłkę w spójniku i w nazwie leku. Dlatego terminologia jest raportowana osobno, a błędy warto przeczytać w `transcripts/`.
- Optymalne wyrównanie bywa niejednoznaczne. Rzadko może to zaniżyć wynik terminu sąsiadującego z innymi błędami.
- Whisper przy trudnych fragmentach stosuje losowe próbkowanie, więc wyniki mogą się różnić między powtórzeniami.
- Krótkie fragmenty nie pokazują błędów narastających w długim nagraniu, np. pętli powtórzeń.
- Na czas wpływają zasilanie, temperatura i inne programy. Pierwsza inferencja po załadowaniu bywa wolniejsza. Mierz na zasilaczu z `--repeats 3`.
