from statistics import mean, median
from math import ceil, log2


def relevant(result, gold):
    """A hit contains at least half of one annotated evidence interval."""
    for start, end in gold:
        overlap = min(result["end"], end) - max(result["start"], start)
        if overlap >= (end - start) / 2:
            return True
    return False


def merged(ranges):
    result = []
    for start, end in sorted(ranges):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def duration(ranges):
    return sum(end-start for start, end in ranges)


def overlap(left, right):
    return sum(max(0, min(b, d)-max(a, c)) for a,b in left for c,d in right)


def temporal_gain(hit, gold):
    """Graded relevance for nDCG: best temporal IoU with a single gold span."""
    start, end = hit["start"], hit["end"]
    return max((max(0, min(end,b)-max(start,a))/(max(end,b)-min(start,a))
                for a,b in gold), default=0)


def temporal_scores(row, k):
    hits = row["hits"][:k]
    spans = [(h["start"], h["end"]) for h in hits]
    found, gold = merged(spans), merged(row["gold"])
    shared = overlap(found, gold)
    retrieved, evidence = duration(found), duration(gold)
    ideal = row["ideal"][:k]
    idcg = sum(g / log2(i+2) for i,g in enumerate(ideal))
    dcg = sum(temporal_gain(h, row["gold"]) / log2(i+2) for i,h in enumerate(hits))
    return {
        "evidence_coverage": shared/evidence,
        "temporal_precision": shared/retrieved if retrieved else 0,
        "temporal_iou": shared/(retrieved + evidence - shared),
        "evidence_recall_at_k": mean(overlap(found, [(a,b)]) >= (b-a)/2 for a,b in row["gold"]),
        "ndcg_at_k": dcg/idcg if idcg else 0,
        "redundancy": 1-retrieved/duration(spans) if duration(spans) else 0,
    }


def summarize(rows, k):
    positive = [row for row in rows if row["answerable"]]
    negative = [row for row in rows if not row["answerable"]]
    ranks = [[i for i, hit in enumerate(row["hits"][:k], 1) if hit["relevant"]]
             for row in positive]
    times = sorted(row["latency_ms"] for row in rows if "latency_ms" in row)
    graded = [temporal_scores(row,k) for row in positive if "ideal" in row]
    temporal = {key: mean(item[key] for item in graded) if graded else None
                for key in ("evidence_coverage","temporal_precision","temporal_iou",
                            "evidence_recall_at_k","ndcg_at_k","redundancy")}
    return {
        "queries": len(rows), "answerable": len(positive), "unanswerable": len(negative),
        "hit_rate_at_k": mean(bool(r) for r in ranks) if ranks else None,
        "mrr_at_k": mean(1 / r[0] if r else 0 for r in ranks) if ranks else None,
        "precision_at_k": mean(len(r) / k for r in ranks) if ranks else None,
        "false_positive_rate": mean(bool(row["hits"][:k]) for row in negative) if negative else None,
        **temporal,
        "latency_median_ms": median(times) if times else None,
        "latency_p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
    }
