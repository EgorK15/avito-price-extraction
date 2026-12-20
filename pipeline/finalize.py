"""Reproduce the two validated rule checks and the narrow Services agreement."""
import argparse
from collections import Counter
from pathlib import Path

from threadpoolctl import threadpool_limits

from price.candidates import partitions
from price.data import check_submission, write_submission
from price.metrics import evaluate
from price.run import dump
from price.service_intent import candidates, estimate, fit_models, training
from .evaluate_rules import CANDIDATE, compare, merge, paired, trial
from .paths import BASE, DATA, OUTPUT, dataset, original
from .service_experiment import FIXED, predict
from .service_numbers import annotations
from .service_retrain import agreement, all_examples, rich, role_heads, train_roles

DEST = Path("runs/final")


def fit_services():
    fit, _ = partitions(BASE, DATA)
    services = [r for r in fit if r.vertical == "Services"]
    keys = {r.id for r in services}
    price = fit_models(training(services, extract=rich), keys)
    roles = train_roles(all_examples(services, annotations()), keys)
    return price, role_heads(roles)


def check_context(rows, pools, base, models):
    groups = {r.id: candidates(r, base[r.id], pools[r.id], narrow=True, spans=list(rich(r)))
              for r in rows if r.vertical == "Services"}
    score = agreement(*(estimate(model, groups) for model in models))
    return predict(base, score, FIXED)


def combine(base, rules, context):
    """Keep the original answer when independent proposals disagree."""
    if base.keys() != context.keys() or not rules.keys() <= base.keys():
        raise ValueError("Mismatched predictions")
    result = context.copy()
    for k, value in rules.items():
        result[k] = value if context[k] in (base[k], value) else base[k]
    return result


def variants(rows, pools, base, context):
    proposals = {r.id: trial(r, base[r.id], pools[r.id]) for r in rows}
    checks = merge(proposals, CANDIDATE)
    return dict(rules=base | checks, context=context, final=combine(base, checks, context))


def assess(rows, base, outputs):
    ref = evaluate(rows, base)
    return {name: dict(scores=evaluate(rows, pred), changes=compare(rows, base, pred, ref),
                       interval=paired(rows, base, pred)) for name, pred in outputs.items()}


def build(split, models):
    filename = "answer.csv" if split == "test" else f"{split}.csv"
    rows = dataset(split)
    pools = original(split, rows)
    base = check_submission(OUTPUT / filename, rows)
    context = check_context(rows, pools, base, models)
    outputs = variants(rows, pools, base, context)
    dest = DEST / filename
    write_submission(dest, rows, outputs["final"])
    if check_submission(dest, rows) != outputs["final"]:
        raise ValueError("Output validation failed")
    print(dest, len(rows), "rows", flush=True)
    for name, pred in outputs.items():
        print(name, dict(Counter(r.vertical for r in rows if pred[r.id] != base[r.id])), flush=True)
    if split != "test":
        report = assess(rows, base, outputs)
        dump(DEST / f"{split}.json", report)
        for name, metrics in report.items():
            print(name, metrics["changes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=("cal", "val", "test"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        fitted = fit_services()
        for split in args.splits:
            build(split, fitted)
