"""Metryki ASR: WER, CER i rozpoznawanie oznaczonej terminologii.

Wyrównanie słów i znaków oblicza jiwer. Moduł nie korzysta z metryk wyszukiwania.
"""
import re
from statistics import mean, median
import unicodedata

import jiwer

NORMALIZATION_VERSION = "pl-asr-1"
NORMALIZATION_RULES = (
    "Unicode NFC; małe litery; polskie znaki zachowane.",
    "Znaki formatujące (np. miękki łącznik) i apostrofy są usuwane bez wstawiania spacji.",
    "Przecinek dziesiętny między cyframi zapisany jako kropka (36,6 = 36.6).",
    "Półpauzy i znak minus ujednolicone do '-', znak mikro (µ) do greckiego mi (μ).",
    "Zachowane: % ° + < > = ± × i pozostałe symbole; '.', ':' i '-' między cyframi; "
    "'/' między literami, cyframi lub %; minus przed liczbą.",
    "Liczba oddzielona od jednostki, % i ° (5mg = 5 mg, 50% = 50 %).",
    "Pozostała interpunkcja, w tym łącznik w wyrazach, zamieniona na spację.",
    "Bez zmian: liczby słowne, skróty, negacje i odmiana wyrazów.",
)

_APOSTROPHES = "'’‘ʼ`´"
_TRANSLATION = str.maketrans({
    **{char: "-" for char in "‐‑‒–—―−"},
    "µ": "μ",
    **{char: None for char in _APOSTROPHES},
})


def _keep(text, index):
    """Czy znak interpunkcyjny na danej pozycji niesie znaczenie."""
    char = text[index]
    before = text[index - 1] if index else " "
    after = text[index + 1] if index + 1 < len(text) else " "
    if char == "%":
        return True
    if char in ".:":
        return before.isdigit() and after.isdigit()
    if char == "/":
        return (before.isalnum() or before == "%") and (after.isalnum() or after == "%")
    if char == "-":
        return after.isdigit() and not before.isalpha()
    return False


def _separate_unit(match):
    # Wykładnik (10⁶) nie jest literą, więc pozostaje przy liczbie.
    return match[0] + " " if match.string[match.end()].isalpha() else match[0]


def normalize(text):
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).lower())
    text = text.translate(_TRANSLATION)
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = "".join(
        char if not unicodedata.category(char).startswith("P") or _keep(text, index) else " "
        for index, char in enumerate(text)
    )
    text = re.sub(r"(?<=\d)(?=[%°])", " ", text)
    # Tylko liczba rozpoczynająca token: "5mg" -> "5 mg", ale "h2o" pozostaje bez zmian.
    text = re.sub(r"(?<![^\W_])(?<!\d[.:/-])\d+(?:[.:/-]\d+)*(?=[^\W\d_])", _separate_unit, text)
    return " ".join(text.split())


def _error_counts(output, reference_length):
    errors = output.substitutions + output.deletions + output.insertions
    return {
        "substitutions": output.substitutions,
        "deletions": output.deletions,
        "insertions": output.insertions,
        "errors": errors,
        "reference_length": reference_length,
        "rate": errors / reference_length,
    }


def find_occurrences(tokens, forms):
    """Rozłączne wystąpienia fraz (pozycja, długość), z pierwszeństwem dłuższej formy."""
    forms = sorted({tuple(form) for form in forms}, key=len, reverse=True)
    found = []
    index = 0
    while index < len(tokens):
        length = next((len(form) for form in forms if tuple(tokens[index:index + len(form)]) == form), 0)
        if length:
            found.append((index, length))
        index += length or 1
    return found


def term_forms(term):
    return [normalize(form).split() for form in term.get("forms") or [term["text"]]]


def _score_terms(terms, reference, hypothesis, alignment):
    matches = {}
    for chunk in alignment:
        if chunk.type == "equal":
            for offset in range(chunk.ref_end_idx - chunk.ref_start_idx):
                matches[chunk.ref_start_idx + offset] = chunk.hyp_start_idx + offset
    rows = []
    for term in terms:
        forms = term_forms(term)
        occurrences = find_occurrences(reference, forms)
        recognized = 0
        for start, length in occurrences:
            positions = [matches.get(index) for index in range(start, start + length)]
            # Wszystkie słowa zgodne i sąsiadujące także w hipotezie.
            recognized += positions[0] is not None and positions == list(
                range(positions[0], positions[0] + length)
            )
        rows.append({
            "text": term["text"],
            "expected": len(occurrences),
            "recognized": recognized,
            "missed": len(occurrences) - recognized,
            "hypothesis_count": len(find_occurrences(hypothesis, forms)),
        })
    return rows


def score_sample(reference, hypothesis, terms=(), no_speech=False):
    """Ocenia próbkę. WER i CER są None dla próbki bez mowy."""
    hypothesis = normalize(hypothesis)
    words = hypothesis.split()
    result = {"no_speech": no_speech, "hypothesis_words": len(words), "wer": None, "cer": None, "terms": []}
    if no_speech:
        return result
    reference = normalize(reference)
    if not reference:
        raise ValueError("Pusta referencja próbki zawierającej mowę.")
    word_output = jiwer.process_words(reference, hypothesis)
    result["wer"] = _error_counts(word_output, len(reference.split()))
    result["cer"] = _error_counts(jiwer.process_characters(reference, hypothesis), len(reference))
    result["terms"] = _score_terms(terms, reference.split(), words, word_output.alignments[0])
    return result


def aggregate_terms(scores):
    """Sumuje wyniki terminów o tej samej znormalizowanej nazwie."""
    totals = {}
    for score in scores:
        for row in score["terms"]:
            total = totals.setdefault(normalize(row["text"]), {
                "text": row["text"], "expected": 0, "recognized": 0, "missed": 0, "hypothesis_count": 0,
            })
            for key in ("expected", "recognized", "missed", "hypothesis_count"):
                total[key] += row[key]
    return [dict(row, recall=row["recognized"] / row["expected"] if row["expected"] else None)
            for row in totals.values()]


def summarize_quality(scores):
    """Agregacja corpus-level: suma błędów przez sumę długości referencji."""
    speech = [score for score in scores if not score["no_speech"]]
    silent = [score for score in scores if score["no_speech"]]
    summary = {"speech_samples": len(speech), "no_speech_samples": len(silent)}
    for metric in ("wer", "cer"):
        rows = [score[metric] for score in speech]
        rates = [row["rate"] for row in rows]
        length = sum(row["reference_length"] for row in rows)
        summary[metric] = sum(row["errors"] for row in rows) / length if length else None
        summary[f"{metric}_mean"] = mean(rates) if rates else None
        summary[f"{metric}_median"] = median(rates) if rates else None
        for key in ("substitutions", "deletions", "insertions", "reference_length"):
            summary[f"{metric}_{key}"] = sum(row[key] for row in rows) if rows else None
    terms = aggregate_terms(speech)
    expected = sum(row["expected"] for row in terms)
    summary["terms_expected"] = expected
    summary["terms_recognized"] = sum(row["recognized"] for row in terms)
    summary["terms_missed"] = expected - summary["terms_recognized"]
    summary["term_recall"] = summary["terms_recognized"] / expected if expected else None
    summary["no_speech_hypothesis_words"] = sum(s["hypothesis_words"] for s in silent) if silent else None
    return summary
