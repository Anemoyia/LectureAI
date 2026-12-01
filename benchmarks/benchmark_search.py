"""Run from the repository root with python -m benchmarks.benchmark_search."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from contextlib import ExitStack
from benchmarks.retrieval_cache import VectorCache
from time import perf_counter
from uuid import uuid4

from benchmarks.metrics import relevant, summarize, temporal_gain
from lectureai import semantic_search as semantic
from lectureai.transcript_search import load_transcript, search_text

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = Path(__file__).parent / "example" / "queries_v1.json"


def load_dataset(path):
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    if spec["version"] != 1 or not isinstance(spec["queries"], list) or not spec["queries"]:
        raise ValueError("Oczekiwano zestawu v1 z co najmniej jednym pytaniem.")
    transcript_path = path.parent / spec["transcript"]
    transcript = load_transcript(transcript_path)
    duration = max(item["end"] for item in transcript)
    ids = set()
    for item in spec["queries"]:
        key, query, gold = item["id"], item["query"], item["relevant_ranges"]
        if not isinstance(key, str) or not key.strip() or key in ids or not isinstance(query, str) or not query.strip():
            raise ValueError(f"Niepoprawny identyfikator lub treść zapytania: {key}")
        ids.add(key)
        if not isinstance(gold, list):
            raise ValueError(f"Oczekiwano listy przedziałów dla {key}")
        for start, end in gold:
            if not all(type(v) in (float, int) and isfinite(v) for v in (start, end)) or not 0 <= start < end <= duration:
                raise ValueError(f"Niepoprawny przedział czasu dla {key}")
    return spec["queries"], transcript, transcript_path


def prepare(method, transcript, cache, args):
    chunks = semantic.create_chunks(transcript, args.max_words, args.overlap)
    if method == "text":
        return lambda q: search_text(chunks, q)[:args.k], chunks, None
    vectors = cache.documents(chunks)
    def retrieve(query):
        # Measure online query encoding even when document vectors are cached.
        query_vector = semantic.normalize_vectors(
            cache.fresh_query(query)
        )
        return semantic.semantic_search(query, chunks, vectors, top_k=args.k,
                                        threshold=args.threshold, query_vector=query_vector)
    return retrieve, chunks, cache.digest


def write_report(directory, report):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                      allow_nan=False), encoding="utf-8")
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        summaries = report["summary"]
        writer = csv.DictWriter(file, fieldnames=["method", *next(iter(summaries.values()))])
        writer.writeheader()
        for method, summary in summaries.items():
            writer.writerow({"method": method, **summary})
    with (directory / "queries.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "id", "latency_ms", "count", "first_relevant_rank"])
        for row in report["results"]:
            rank = next((i for i, hit in enumerate(row["hits"], 1) if hit["relevant"]), "")
            writer.writerow([row["method"], row["id"], row["latency_ms"], len(row["hits"]), rank])
    from PIL import Image, ImageDraw
    canvas = Image.new("RGB", (660, 65 + 100 * len(summaries)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"Retrieval quality @ {report['config']['k']}   |   scale 0 - 1", fill="black")
    for i, (method, summary) in enumerate(summaries.items()):
        y = 36 + i * 100
        draw.text((12, y), method, fill="black")
        for j, metric in enumerate(("hit_rate_at_k", "mrr_at_k", "precision_at_k")):
            value = summary[metric]
            top = y + 18 + j * 20
            draw.text((25, top), metric, fill="black")
            if value is not None:
                if value > 0:
                    draw.rectangle((160, top, 160 + 380 * value, top + 12), fill="#276e99")
                draw.text((555, top), f"{value:.3f}", fill="black")
            else:
                draw.text((555, top), "N/A", fill="black")
    canvas.save(directory / "quality.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=EXAMPLE)
    parser.add_argument("--output", type=Path, default=ROOT / "data/evaluation/runs")
    parser.add_argument("--methods", nargs="+", choices=("text", "embeddinggemma"), default=["text", "embeddinggemma"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-words", type=int, default=80)
    parser.add_argument("--overlap", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=.35)
    parser.add_argument("--model", default="embeddinggemma", help="Model dla metody gęstej")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/evaluation/vectors.sqlite")
    parser.add_argument("--query-prefix")
    parser.add_argument("--document-prefix")
    args = parser.parse_args(argv)
    if args.k < 1 or args.max_words < 1 or args.overlap < 0 or not -1 <= args.threshold <= 1:
        parser.error("Sprawdź k, max-words, overlap oraz threshold.")
    queries, transcript, source = load_dataset(args.dataset)
    started = datetime.now(timezone.utc)
    report = {"started_utc": started.isoformat(), "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
              "transcript_sha256": sha256(source.read_bytes()).hexdigest(), "config": {
                  key: getattr(args, key) for key in ("k", "max_words", "overlap", "threshold")
              }, "results": [], "summary": {}}
    with ExitStack() as stack:
        cache = None
        if "embeddinggemma" in args.methods:
            cache = VectorCache(args.cache, args.model, args.query_prefix, args.document_prefix)
            stack.callback(cache.close)
            report["embedding"] = dict(model=args.model, query_prefix=cache.query_prefix,
                                       document_prefix=cache.document_prefix)
        for method in dict.fromkeys(args.methods):
            begin = perf_counter()
            retrieve, chunks, digest = prepare(method, transcript, cache, args)
            method = args.model if digest else method
            setup_ms = (perf_counter() - begin) * 1000
            rows = []
            for item in queries:
                begin = perf_counter()
                hits = retrieve(item["query"])
                elapsed = (perf_counter() - begin) * 1000
                gold = item["relevant_ranges"]
                rows.append({"method": method, "id": item["id"], "query": item["query"],
                             "ideal": sorted((temporal_gain(c, gold) for c in chunks), reverse=True)[:args.k],
                             "gold": gold, "answerable": bool(gold), "latency_ms": elapsed,
                             "hits": [dict(hit, relevant=relevant(hit, gold)) for hit in hits]})
            if digest and semantic.embedding_model_digest(args.model) != digest:
                raise RuntimeError("Model zmienił się w czasie eksperymentu.")
            report["results"].extend(rows)
            report["summary"][method] = dict(summarize(rows, args.k), setup_ms=setup_ms,
                                              chunks=len(chunks), model_digest=digest)
    directory = args.output / (started.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    write_report(directory, report)
    print(directory)
    return directory


if __name__ == "__main__":
    main()
