"""Tabele CSV i wykresy PNG tworzone z report.json benchmarku ASR."""
import csv
from math import ceil

from PIL import Image, ImageDraw, ImageFont

SUMMARY_FIELDS = (
    "samples", "completed_samples", "complete", "wer", "wer_mean", "wer_median", "wer_substitutions",
    "wer_deletions", "wer_insertions", "wer_reference_length", "cer", "cer_mean", "cer_median",
    "terms_expected", "terms_recognized", "terms_missed", "term_recall", "no_speech_samples",
    "no_speech_hypothesis_words", "audio_seconds", "transcription_seconds", "rtf",
    "seconds_per_audio_minute", "peak_rss_mb",
)
CONFIG_FIELDS = ("model", "device", "compute_type", "cpu_threads", "language", "beam_size", "vad_filter",
                 "condition_on_previous_text", "word_timestamps")
INK, MUTED, GRID, AXIS, BAR = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def write_csv(path, fieldnames, rows):
    """UTF-8 z BOM: poprawne polskie znaki w Excelu, a Pandas odczytuje plik bez dodatkowych opcji."""
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summary_row(entry):
    config = entry["config"]
    return {
        "configuration": entry["name"], **{key: config[key] for key in CONFIG_FIELDS},
        "initial_prompt": bool(config["initial_prompt"]), "revision": entry["model"]["revision"],
        "load_seconds": entry["load_seconds"], "model_reused": entry["model_reused"], "error": entry["error"],
        **{key: entry["summary"].get(key) for key in SUMMARY_FIELDS},
    }


def sample_rows(report):
    details = {sample["id"]: sample for sample in report["dataset"]["samples"]}
    for entry in report["configurations"]:
        for row in entry["results"]:
            quality = row.get("quality") or {}
            result = {
                "configuration": entry["name"], "id": row["id"], "status": row["status"], "error": row["error"],
                "tags": ";".join(details[row["id"]]["tags"]), "no_speech": details[row["id"]]["no_speech"],
            }
            for metric in ("wer", "cer"):
                values = quality.get(metric) or {}
                for key in ("rate", "substitutions", "deletions", "insertions", "reference_length"):
                    result[metric if key == "rate" else f"{metric}_{key}"] = values.get(key)
            terms = quality.get("terms", [])
            result.update(
                hypothesis_words=quality.get("hypothesis_words"),
                terms_expected=sum(term["expected"] for term in terms),
                terms_recognized=sum(term["recognized"] for term in terms),
                **{key: row.get(key) for key in (
                    "duration_seconds", "duration_after_vad_seconds", "transcription_seconds", "rtf",
                    "seconds_per_audio_minute", "peak_rss_mb", "identical_repeats")},
            )
            yield result


def term_rows(report):
    for entry in report["configurations"]:
        for row in entry["results"]:
            for term in (row.get("quality") or {}).get("terms", []):
                yield {"configuration": entry["name"], "id": row["id"], "term": term["text"],
                       **{key: term[key] for key in ("expected", "recognized", "missed", "hypothesis_count")}}


def write_tables(directory, report):
    entries = report["configurations"]
    write_csv(directory / "summary.csv",
              ["configuration", *CONFIG_FIELDS, "initial_prompt", "revision", "load_seconds", "model_reused",
               "error", *SUMMARY_FIELDS], [summary_row(entry) for entry in entries])
    fields = ["configuration", "id", "status", "error", "tags", "no_speech"]
    for metric in ("wer", "cer"):
        fields += [metric, *(f"{metric}_{key}" for key in
                             ("substitutions", "deletions", "insertions", "reference_length"))]
    fields += ["hypothesis_words", "terms_expected", "terms_recognized", "duration_seconds",
               "duration_after_vad_seconds", "transcription_seconds", "rtf", "seconds_per_audio_minute",
               "peak_rss_mb", "identical_repeats"]
    write_csv(directory / "samples.csv", fields, sample_rows(report))
    write_csv(directory / "terms.csv", ["configuration", "id", "term", "expected", "recognized", "missed",
                                        "hypothesis_count"], term_rows(report))
    draw_quality(directory / "quality.png", entries)
    draw_performance(directory / "performance.png", entries)


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def _labels(entries):
    return [f"{index}. {entry['name']}" if len(entry["name"]) <= 34 else f"{index}. {entry['name'][:33]}…"
            for index, entry in enumerate(entries, 1)]


def _bars(draw, top, title, labels, values, limit, text, reference=None):
    draw.text((24, top), title, fill=INK, font=_font(17))
    left, width, first = 320, 440, top + 32
    bottom = first + 28 * len(values)
    if reference is not None and reference <= limit:
        x = left + width * reference / limit
        draw.line((x, first, x, bottom), fill=MUTED, width=1)
    for index, (label, value) in enumerate(zip(labels, values)):
        y = first + 28 * index
        draw.text((24, y + 4), label, fill=MUTED, font=_font(14))
        end = left + width * (value or 0) / limit
        if value:
            draw.rectangle((left, y + 6, max(left + 1, end), y + 20), fill=BAR)
        draw.text((end + 8, y + 4), "brak danych" if value is None else text(value),
                  fill=MUTED if value is None else INK, font=_font(14))
    draw.line((left, first, left, bottom), fill=AXIS, width=1)
    return bottom + 24


def draw_quality(path, entries):
    labels = _labels(entries)
    canvas = Image.new("RGB", (860, 60 + 3 * (56 + 28 * len(entries))), "white")
    draw = ImageDraw.Draw(canvas)
    errors = [entry["summary"].get(key) or 0 for entry in entries for key in ("wer", "cer")]
    limit = max(1.0, *errors)
    top = 24
    for key, title, scale in (("wer", "WER, niżej = lepiej", limit), ("cer", "CER, niżej = lepiej", limit),
                              ("term_recall", "Rozpoznane terminy, wyżej = lepiej", 1.0)):
        top = _bars(draw, top, title, labels, [entry["summary"].get(key) for entry in entries], scale,
                    lambda value: f"{100 * value:.1f}%")
    canvas.save(path)


def draw_performance(path, entries):
    labels = _labels(entries)
    canvas = Image.new("RGB", (860, 500 + 28 * len(entries)), "white")
    draw = ImageDraw.Draw(canvas)
    values = [entry["summary"].get("rtf") for entry in entries]
    limit = max(1.0, *(value or 0 for value in values)) * 1.05
    top = _bars(draw, 24, "RTF, niżej = szybciej (linia: czas rzeczywisty)", labels, values, limit,
                lambda value: f"{value:.2f}", reference=1.0)
    draw.text((24, top), "Jakość a czas, najlepiej lewy dolny róg", fill=INK, font=_font(17))
    draw.text((24, top + 26), "WER [%]; numery odpowiadają listom konfiguracji", fill=MUTED, font=_font(14))
    points = [(index, entry["summary"]["seconds_per_audio_minute"], 100 * entry["summary"]["wer"])
              for index, entry in enumerate(entries, 1)
              if entry["summary"].get("wer") is not None
              and entry["summary"].get("seconds_per_audio_minute") is not None]
    left, right, upper, lower = 80, 820, top + 60, top + 340
    max_x = max((point[1] for point in points), default=1) * 1.15 or 1
    max_y = max(5, ceil(max((point[2] for point in points), default=1) * 1.15))
    for step in range(5):
        y = lower - (lower - upper) * step / 4
        x = left + (right - left) * step / 4
        draw.line((left, y, right, y), fill=AXIS if step == 0 else GRID, width=1)
        draw.text((left - 10, y), f"{max_y * step / 4:.1f}", fill=MUTED, font=_font(13), anchor="rm")
        draw.text((x, lower + 8), f"{max_x * step / 4:.1f}", fill=MUTED, font=_font(13), anchor="ma")
    draw.text(((left + right) / 2, lower + 30), "Sekundy transkrypcji na minutę audio",
              fill=MUTED, font=_font(14), anchor="ma")
    for index, seconds, wer in points:
        x = left + (right - left) * seconds / max_x
        y = lower - (lower - upper) * wer / max_y
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=BAR, outline="white", width=2)
        draw.text((x + 12, y), str(index), fill=INK, font=_font(14), anchor="lm")
    if not points:
        draw.text(((left + right) / 2, (upper + lower) / 2), "brak danych", fill=MUTED, font=_font(14), anchor="mm")
    canvas.save(path)
