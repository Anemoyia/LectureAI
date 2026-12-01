# Praca nad LectureAI

- Zacznij od README i dokumentów w `docs/`. Przy pracy w ChatGPT lub Gemini udostępnij te same pliki jako kontekst sesji.
- Sprawdzaj oba punkty wejścia, `app.py` i `main.py`, przy zmianie współdzielonego modułu.
- Używaj syntetycznych danych w przykładach i testach. Prywatne nagrania, transkrypcje i indeksy trzymaj lokalnie poza Gitem i poza kontekstem usług chmurowych.
- Aktualizuj status przy zmianie funkcji. Rozróżniaj analizę kodu, kontrolę składni, test z atrapami i test integracyjny. Podaj scenariusz i wynik.
- Przy zmianie modelu lub parametrów wyszukiwania wyjaśnij decyzję i zaproponuj pomiar na tych samych zapytaniach i danych przed zmianą i po niej.

## Git workflow

- Keep the main branch stable.
- Create a separate branch for each independent task.
- Use branch prefixes: feature/, fix/, refactor/, docs/, test/, chore/, experiment/.
- Follow the Conventional Commits standard.
- Write commit messages in English.
- Keep commits small, logical and focused.
- Do not combine unrelated changes in one commit or pull request.
- Describe the purpose, implementation, testing and known limitations of each pull request.
- Update project documentation when introducing significant changes.
- Update CHANGELOG.md when appropriate.
- Never commit private lecture recordings, transcripts, credentials or generated model files.
- Do not commit, push, merge or delete branches without explicit user approval.
- Never claim that tests passed unless they were actually executed.