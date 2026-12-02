"""Evaluate a dense retrieval grid without re-embedding per threshold or K."""
import argparse
from contextlib import closing
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from benchmarks.benchmark_search import EXAMPLE, ROOT, load_dataset
from benchmarks.metrics import relevant, summarize, temporal_gain
from benchmarks.retrieval_cache import VectorCache
from lectureai.semantic_search import create_chunks


def evaluate(queries, chunks, scores, thresholds, ks):
    order = np.argsort(scores, axis=1)[:, ::-1]
    ideals = [sorted((temporal_gain(c, q["relevant_ranges"]) for c in chunks), reverse=True)
              for q in queries]
    for threshold, k in product(thresholds, ks):
        rows = []
        for i, query in enumerate(queries):
            gold = query["relevant_ranges"]
            hits = [dict(chunks[j], relevant=relevant(chunks[j], gold)) for j in order[i, :k]
                    if scores[i, j] >= threshold]
            rows.append(dict(answerable=bool(gold), gold=gold, hits=hits, ideal=ideals[i]))
        yield dict(k=k, threshold=threshold, **summarize(rows, k))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=EXAMPLE)
    p.add_argument("--cache", type=Path, default=ROOT / "data/evaluation/vectors.sqlite")
    p.add_argument("--output", type=Path, default=ROOT / "data/evaluation/runs")
    p.add_argument("--model", default="embeddinggemma")
    p.add_argument("--query-prefix")
    p.add_argument("--document-prefix")
    p.add_argument("--max-words", type=int, nargs="+", default=[40,80,120,160])
    p.add_argument("--overlap", type=int, nargs="+", default=[0,1,3])
    p.add_argument("--threshold", type=float, nargs="+", default=[.25,.35,.45,.55])
    p.add_argument("--k", type=int, nargs="+", default=[1,3,5])
    args = p.parse_args(argv)
    if min(args.k + args.max_words) < 1 or min(args.overlap) < 0 or any(not -1 <= t <= 1 for t in args.threshold):
        p.error("Niepoprawne parametry siatki.")
    queries, transcript, source = load_dataset(args.dataset)
    if not any(q["relevant_ranges"] for q in queries):
        p.error("Strojenie wymaga pytań z oznaczonym dowodem.")
    rows = []
    begin = perf_counter()
    with closing(VectorCache(args.cache, args.model, args.query_prefix, args.document_prefix)) as cache:
        questions = cache.queries([q["query"] for q in queries])
        for words, overlap in product(args.max_words, args.overlap):
            chunks = create_chunks(transcript, words, overlap)
            vectors = cache.documents(chunks)
            scores = questions @ vectors.T
            rows.extend(dict(max_words=words, overlap=overlap, chunks=len(chunks), **result)
                        for result in evaluate(queries, chunks, scores, args.threshold, args.k))
    rows.sort(key=lambda r: (-r["temporal_iou"], r["false_positive_rate"] or 0, -r["mrr_at_k"]))
    report = dict(dataset_sha256=sha256(args.dataset.read_bytes()).hexdigest(),
                  transcript_sha256=sha256(source.read_bytes()).hexdigest(),
                  model=args.model, model_digest=cache.digest, query_prefix=cache.query_prefix,
                  document_prefix=cache.document_prefix, objective="temporal_iou",
                  elapsed_seconds=perf_counter()-begin, configurations=rows)
    directory = args.output / ("tuning-" + uuid4().hex)
    directory.mkdir(parents=True)
    (directory / "grid.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (directory / "grid.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(directory)
    return directory


if __name__ == "__main__":
    main()
