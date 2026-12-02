"""Compare grid winners or single benchmark summaries on identical inputs."""
import argparse
import csv
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    writer = csv.writer(sys.stdout)
    writer.writerow(["report","method","words","overlap","k","threshold","mrr","temporal_iou","ndcg","redundancy"])
    fingerprint = None
    for path in args.reports:
        if path.is_dir():
            path = path / ("grid.json" if (path / "grid.json").is_file() else "report.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        key = (data["dataset_sha256"], data["transcript_sha256"])
        if fingerprint is not None and fingerprint != key:
            parser.error("Raporty dotyczą różnych danych lub etykiet.")
        fingerprint = key
        if "configurations" in data:
            rows = [(data["model"], data["configurations"][0])]
        else:
            rows = [(method, {**data["config"], **summary}) for method, summary in data["summary"].items()]
        for method, row in rows:
            writer.writerow([path.parent.name, method, row["max_words"], row["overlap"], row["k"],
                             row["threshold"], row["mrr_at_k"], row.get("temporal_iou"),
                             row.get("ndcg_at_k"), row.get("redundancy")])


if __name__ == "__main__":
    main()
