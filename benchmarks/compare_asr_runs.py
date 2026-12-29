"""Porównuje raporty ASR oparte na tych samych próbkach, referencjach i normalizacji.

Pierwsza konfiguracja jest punktem odniesienia dla różnic. Program nie wskazuje zwycięzcy.
"""
import argparse
import json
from pathlib import Path
import sys

from benchmarks.asr_report import write_csv

REPORT_VERSION = 1
QUALITY = ("wer", "cer", "term_recall")
PERFORMANCE = ("rtf", "peak_rss_mb")
FIELDS = ["run", "configuration", "complete", "wer", "delta_wer", "cer", "delta_cer", "term_recall",
          "delta_term_recall", "terms_expected", "no_speech_hypothesis_words", "rtf", "delta_rtf",
          "peak_rss_mb", "delta_peak_rss_mb", "dominated_by"]


def load_report(path):
    path = path / "report.json" if path.is_dir() else path
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Nie można wczytać raportu {path}: {error}") from error
    if (not isinstance(report, dict) or report.get("kind") != "asr_benchmark"
            or report.get("schema_version") != REPORT_VERSION):
        raise ValueError(f"{path} nie jest raportem ASR w wersji {REPORT_VERSION}.")
    return report


def differences(first, other):
    """Powody, dla których wyników jakości nie wolno zestawiać."""
    reasons = []
    if first["normalization"]["version"] != other["normalization"]["version"]:
        reasons.append("różne reguły normalizacji")
    if first["dataset"]["split"] != other["dataset"]["split"]:
        reasons.append("różne podzbiory (split)")
    left, right = ({sample["id"]: sample for sample in report["dataset"]["samples"]} for report in (first, other))
    if set(left) != set(right):
        reasons.append("różne próbki: " + ", ".join(sorted(set(left) ^ set(right))))
    for key, label in (("audio_sha256", "audio"), ("reference_sha256", "referencje"),
                       ("medical_terms", "oznaczenia terminów"), ("no_speech", "oznaczenia ciszy")):
        changed = sorted(name for name in set(left) & set(right) if left[name][key] != right[name][key])
        if changed:
            reasons.append(f"różne {label}: {', '.join(changed)}")
    return reasons


def dominated_by(row, rows, metrics):
    """Konfiguracje nie gorsze w każdej metryce i lepsze w co najmniej jednej (Pareto)."""
    def costs(item):
        return [None if item[key] is None else -item[key] if key == "term_recall" else item[key]
                for key in metrics]
    own = costs(row)
    if None in own:
        return []
    return [f"{other['run']}/{other['configuration']}" for other in rows
            if other is not row and None not in costs(other)
            and all(a <= b for a, b in zip(costs(other), own)) and costs(other) != own]


def compare(reports):
    """Zwraca (wiersze, ostrzeżenia). ValueError oznacza niezgodne dane."""
    first = reports[0]
    warnings = []
    for report in reports[1:]:
        if reasons := differences(first, report):
            raise ValueError(f"Raportów {first['run_id']} i {report['run_id']} nie można porównać: "
                             + "; ".join(reasons))
    same_hardware = all(report["environment"]["hardware"] == first["environment"]["hardware"]
                        and report["environment"]["os"] == first["environment"]["os"] for report in reports)
    if not same_hardware:
        warnings.append("Różny sprzęt lub system: porównuj tylko jakość, nie RTF ani pamięć.")
    for key, label in (("packages", "wersje bibliotek"), ("python", "wersje Pythona")):
        if any(report["environment"][key] != first["environment"][key] for report in reports):
            warnings.append(f"Różne {label}: mogą wpływać na jakość i czas.")
    if any(report["repeats"] != first["repeats"] for report in reports):
        warnings.append("Różna liczba powtórzeń: pomiary czasu mają różną wiarygodność.")
    if any(report["environment"]["git"]["dirty"] for report in reports):
        warnings.append("Co najmniej jeden raport powstał z niezapisanymi zmianami w repozytorium.")

    rows = []
    for report in reports:
        for entry in report["configurations"]:
            summary = entry["summary"]
            if not summary["complete"]:
                warnings.append(f"{report['run_id']}/{entry['name']}: pomiar niekompletny, metryki pominięte.")
            rows.append({"run": report["run_id"], "configuration": entry["name"], "complete": summary["complete"],
                         **{key: summary.get(key) for key in
                            (*QUALITY, "terms_expected", "no_speech_hypothesis_words", *PERFORMANCE)}})
    metrics = [key for key in QUALITY + PERFORMANCE if key in QUALITY or same_hardware]
    # Metryka niedostępna dla całego zbioru (np. brak oznaczonych terminów) nie blokuje analizy.
    metrics = [key for key in metrics if any(row[key] is not None for row in rows)]
    base = rows[0]
    for row in rows:
        for key in QUALITY + PERFORMANCE:
            allowed = key in metrics and row[key] is not None and base[key] is not None
            row[f"delta_{key}"] = row[key] - base[key] if allowed else None
        row["dominated_by"] = "; ".join(dominated_by(row, rows, metrics)) if metrics else ""
    return rows, warnings


def format_table(rows):
    def percent(value, delta=None):
        if value is None:
            return "-"
        return f"{100 * value:.1f}%" + (f" ({100 * delta:+.1f})" if delta is not None else "")

    def number(value, delta, digits):
        if value is None:
            return "-"
        return f"{value:.{digits}f}" + (f" ({delta:+.{digits}f})" if delta is not None else "")

    header = ["Uruchomienie", "Konfiguracja", "WER (p.p.)", "CER (p.p.)", "Terminy (p.p.)", "RTF", "RSS MB",
              "Zdominowana przez"]
    table = [header] + [[
        row["run"], row["configuration"], percent(row["wer"], row["delta_wer"]),
        percent(row["cer"], row["delta_cer"]), percent(row["term_recall"], row["delta_term_recall"]),
        number(row["rtf"], row["delta_rtf"], 2), number(row["peak_rss_mb"], row["delta_peak_rss_mb"], 0),
        row["dominated_by"] or "-",
    ] for row in rows]
    widths = [max(len(line[column]) for line in table) for column in range(len(header))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", type=Path, nargs="+", help="Katalogi uruchomień lub pliki report.json")
    parser.add_argument("--output", type=Path, help="Opcjonalny plik CSV z porównaniem")
    args = parser.parse_args(argv)
    try:
        rows, warnings = compare([load_report(path) for path in args.reports])
    except ValueError as error:
        parser.error(str(error))
    print(format_table(rows))
    for warning in warnings:
        print(f"Ostrzeżenie: {warning}", file=sys.stderr)
    if args.output:
        write_csv(args.output, FIELDS, rows)
    return rows


if __name__ == "__main__":
    main()
