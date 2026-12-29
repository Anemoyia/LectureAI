import pytest

from benchmarks.asr_metrics import aggregate_terms, normalize, score_sample, summarize_quality


def term(text, *forms):
    return {"text": text, **({"forms": list(forms)} if forms else {})}


def test_perfect_match_ignores_case_and_punctuation():
    score = score_sample("Nerw błędny, czyli X.", "nerw błędny czyli x")
    assert score["wer"]["rate"] == score["cer"]["rate"] == 0


@pytest.mark.parametrize("hypothesis, counts", [
    ("a x c d", (1, 0, 0)), ("a b d", (0, 1, 0)), ("a b c c2 d", (0, 0, 1)), ("", (0, 4, 0)),
])
def test_word_errors(hypothesis, counts):
    wer = score_sample("a b c d", hypothesis)["wer"]
    assert (wer["substitutions"], wer["deletions"], wer["insertions"]) == counts
    assert wer["rate"] == sum(counts) / 4


def test_wer_may_exceed_one():
    assert score_sample("tak", "nie nie nie")["wer"]["rate"] == 3


def test_cer():
    cer = score_sample("kot", "kod")["cer"]
    assert (cer["errors"], cer["reference_length"]) == (1, 3)
    # Spacja jest znakiem.
    assert score_sample("a b", "ab")["cer"]["rate"] == pytest.approx(1 / 3)


def test_diacritics_are_significant():
    assert score_sample("łąka", "laka")["wer"]["rate"] == 1
    assert score_sample("łąka", "laka")["cer"]["errors"] == 2


@pytest.mark.parametrize("raw, expected", [
    ("  Żółć\n\tI  ", "żółć i"),
    ("z\u0307o\u0301łc\u0301", "żółć"),
    ("„Nie”, nie ma!", "nie nie ma"),
    ("36,6°C oraz 36.6 °C", "36.6 °c oraz 36.6 °c"),
    ("5mg/dl, 5 mg/dl", "5 mg/dl 5 mg/dl"),
    ("5\u00b5g i 5 \u03bcg", "5 μg i 5 μg"),
    ("RR 120/80, 50% 50 %", "rr 120/80 50 % 50 %"),
    ("5–10 dni, 5-10 dni", "5-10 dni 5-10 dni"),
    ("temperatura −5", "temperatura -5"),
    ("przedsionkowo-komorowy", "przedsionkowo komorowy"),
    ("COVID-19, H2O, Na+, 10⁶", "covid 19 h2o na+ 10⁶"),
    ("Parkinson'a np. dr.", "parkinsona np dr"),
    ("pięć i 5", "pięć i 5"),
    ("...", ""),
])
def test_normalization(raw, expected):
    assert normalize(raw) == expected
    assert normalize(expected) == expected


def test_terms_use_alignment_and_ignore_repetitions():
    reference = "nerw błędny unerwia serce a nerw błędny hamuje"
    score = score_sample(reference, "nerw błędny nerw błędny unerwia serce a nerw biedny hamuje",
                         [term("nerw błędny")])
    row = score["terms"][0]
    assert (row["expected"], row["recognized"], row["missed"], row["hypothesis_count"]) == (2, 1, 1, 2)


def test_term_must_be_contiguous_and_in_place():
    terms = [term("nerw błędny")]
    assert score_sample("to nerw błędny", "to nerw jest błędny", terms)["terms"][0]["recognized"] == 0
    # Termin wypowiedziany gdzie indziej nie zalicza pominiętego wystąpienia.
    moved = score_sample("nerw błędny a b c d e f", "a b c d e f nerw błędny", terms)["terms"][0]
    assert (moved["recognized"], moved["hypothesis_count"]) == (0, 1)


def test_inflected_forms_require_the_spoken_form():
    terms = [term("nerw błędny", "nerw błędny", "nerwu błędnego")]
    reference = "nerw błędny i jądro nerwu błędnego"
    assert score_sample(reference, reference, terms)["terms"][0]["recognized"] == 2
    assert score_sample(reference, "nerw błędny i jądro nerw błędny", terms)["terms"][0]["recognized"] == 1


def test_silence_and_empty_reference():
    score = score_sample("", "Dziękuję za uwagę.", no_speech=True)
    assert score["wer"] is None and score["cer"] is None and score["hypothesis_words"] == 3
    summary = summarize_quality([score])
    assert summary["wer"] is None and summary["term_recall"] is None
    assert summary["no_speech_hypothesis_words"] == 3
    with pytest.raises(ValueError):
        score_sample("...", "x")


def test_corpus_level_aggregation():
    scores = [
        score_sample("a", "x", [term("A")]),
        score_sample("a b c d e f g h i", "a b c d e f g h i", [term("a")]),
        score_sample("", "szum", no_speech=True),
    ]
    summary = summarize_quality(scores)
    assert summary["wer"] == pytest.approx(0.1)
    assert summary["wer_mean"] == summary["wer_median"] == 0.5
    assert summary["cer"] == pytest.approx(1 / 18)
    assert (summary["terms_expected"], summary["terms_recognized"], summary["term_recall"]) == (2, 1, 0.5)
    assert len(aggregate_terms(scores)) == 1
