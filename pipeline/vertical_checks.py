"""Measure marginal effects of price checks relative to the submitted pipeline."""
import csv

from price.data import VERTICALS, check_submission
from price.metrics import evaluate
from .evaluate_rules import CANDIDATE, compare, datasets, merge, trial
from .finalize import DEST as FINAL, combine
from .postprocess import apply
from .service_experiment import FIXED, predict
from .service_numbers import DEST


def context_predictions(split, base):
    scores = {}
    with (DEST / "scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["split"] != split or r["mode"] != "rich_agreement":
                continue
            k = r["chat_id"]
            if base[k] != r["old"]:
                raise ValueError("Recompute contextual predictions")
            scores.setdefault(k, {})[r["task"]] = r["proposed"], float(r["score"])
    return predict(base, scores, FIXED)


def main():
    results = []
    for split, rows, pools, raw in datasets():
        base = apply(rows, raw, pools)
        context = context_predictions(split, base)
        changes = {r.id: trial(r, base[r.id], pools[r.id]) for r in rows}

        def apply_checks(names):
            return combine(base, merge(changes, names), context)

        final = apply_checks(CANDIDATE)
        if split != "fit_reader" and final != check_submission(FINAL / f"{split}.csv", rows):
            raise ValueError("Reference mismatch")
        before = evaluate(rows, final)
        for rule in (*CANDIDATE, "money_limit", "rent_intent", "expected_budget", "installment"):
            remove = rule in CANDIDATE
            names = tuple(k for k in CANDIDATE if k != rule) if remove else (*CANDIDATE, rule)
            pred = apply_checks(names)
            for vertical in (*VERTICALS, "all"):
                current = pred if vertical == "all" else final | {
                    r.id: pred[r.id] for r in rows if r.vertical == vertical}
                report = compare(rows, final, current, before)
                results.append(dict(split=split, vertical=vertical, action="remove" if remove else "add",
                                    rule=rule, **report))
                if vertical == "all" or (vertical == "Transport" and rule == "later"):
                    print(split, vertical, rule, round(report["delta"], 6),
                          report["fixed"], report["broken"], report["other"], flush=True)
    with (DEST / "vertical_checks.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
