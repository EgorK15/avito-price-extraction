"""Exact-match F1 and a rejection threshold learned only on calibration data."""
from dataclasses import dataclass

from .data import VERTICALS, NONE


@dataclass(frozen=True)
class Candidate:
    text: str
    score: float
    message: int
    start: int
    end: int


def counts(rows, predictions):
    t = sum(r.positive for r in rows)
    p = sum(predictions[r.id] != NONE for r in rows)
    c = sum(r.positive and predictions[r.id] == r.target for r in rows)
    extra = sum(not r.positive and predictions[r.id] != NONE for r in rows)
    wrong = p - extra - c
    return dict(rows=len(rows), T=t, P=p, C=c, extra=extra, wrong=wrong, missed=t-wrong-c,
                f1=2*c / (p+t) if p+t else 0.0)


def evaluate(rows, predictions):
    if any(r.target is None for r in rows):
        raise ValueError("Cannot evaluate unlabeled data")
    result = {v: counts([r for r in rows if r.vertical == v], predictions) for v in VERTICALS}
    result["macro_f1"] = sum(d["f1"] for d in result.values()) / len(result)
    return result


def decide(rows, options, thresholds):
    return {r.id: options[r.id][0].text
            if options[r.id] and options[r.id][0].score >= thresholds[r.vertical] else NONE
            for r in rows}


def calibrate(rows, options):
    """Grid on logits. Shrink the per-vertical optima toward a common threshold."""
    if any(r.target is None for r in rows):
        raise ValueError("Calibration requires labels")
    grid = [i * 0.25 for i in range(-32, 33)]
    table = {}
    for v in VERTICALS:
        group = [r for r in rows if r.vertical == v]
        t = sum(r.positive for r in group)
        if not t:
            raise ValueError(f"No calibration positives for {v}")
        samples = [(options[r.id][0].score, options[r.id][0].text == r.target)
                   for r in group if options[r.id]]
        table[v] = {
            k: 2 * sum(hit for score, hit in samples if score >= k) /
            (t + sum(score >= k for score, _ in samples)) for k in grid
        }
    common = max(grid, key=lambda k: (sum(table[v][k] for v in VERTICALS), -abs(k)))
    thresholds = {}
    for v in VERTICALS:
        local = max(grid, key=lambda k: (table[v][k], -abs(k-common)))
        positives = sum(r.positive and r.vertical == v for r in rows)
        thresholds[v] = common + (local-common) * positives / (positives+100)
    return thresholds
