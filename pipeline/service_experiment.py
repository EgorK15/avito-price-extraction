"""Compare three independent context classifiers on labeled splits only."""
import csv
import json
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from price.data import check_submission
from price.metrics import counts, evaluate
from price.service_context import proposal
from price.service_intent import TASKS, candidates, contexts, decide, estimate, fit_models, training
from .evaluate_rules import compare, datasets, paired
from .paths import OUTPUT
from .postprocess import apply

DEST = Path("runs/service_intent")
GRID = (.3, .4, .5, .6, .7, .8, .9, .95, .99, 1.01)
FIXED = dict.fromkeys(TASKS, .5)


def options(rows, base, pools, *, extract=contexts):
    wide, narrow, original = {}, {}, {}
    for row in rows:
        key = row.id
        args = replace(row, id="", target=None), base[key], pools[key]
        spans = list(extract(args[0]))
        wide[key] = candidates(*args, spans=spans)
        narrow[key] = candidates(*args, narrow=True, spans=spans)
        edit = proposal(*args)
        original[key] = {edit.reason: (edit.price, 1.)} if edit and edit.reason in TASKS else {}
    return wide, narrow, original


def predict(base, scores, thresholds, tasks=TASKS):
    result = base.copy()
    for key, group in scores.items():
        result[key] = decide(base[key], group, thresholds, tasks)
    return result


def tune(rows, base, scores):
    """Select by Services exact F1. Ties favor fewer edits, then a higher cutoff."""
    selected = {}
    for task in TASKS:
        def score(t):
            pred = predict(base, scores, {task: t}, (task,))
            return counts(rows, pred)["f1"], -sum(base[k] != pred[k] for k in scores), t
        selected[task] = max(GRID, key=score)
    return selected


def partitions(rows):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=72)
    return [{rows[i].id for i in held} for _, held in splitter.split(rows, [r.positive for r in rows])]


def crossfit(rows, base, wide, narrow, examples, pooled):
    """OOF scores and nested cutoff selection. Hold out entire chats, including repeated mentions."""
    folds = partitions(rows)
    keys = set(wide)
    broad, focused, nested = {}, {}, {}
    transfer, transfer_narrow = {}, {}
    pooled_keys = {k for group in pooled.values() for k, _, _ in group}
    inner = [{} for _ in folds]
    fold_cuts = []
    for held in folds:
        models = fit_models(examples, keys - held)
        broad.update(estimate(models, {k: wide[k] for k in held}))
        focused.update(estimate(models, {k: narrow[k] for k in held}))
        models = fit_models(pooled, pooled_keys - held)
        transfer.update(estimate(models, {k: wide[k] for k in held}))
        transfer_narrow.update(estimate(models, {k: narrow[k] for k in held}))
    # For folds i and j the same model can make both inner predictions.
    for i, j in combinations(range(len(folds)), 2):
        models = fit_models(examples, keys - folds[i] - folds[j])
        for a, b in ((i, j), (j, i)):
            inner[a].update(estimate(models, {k: narrow[k] for k in folds[b]}))
    for held, scores in zip(folds, inner):
        if scores.keys() != keys - held:
            raise ValueError("Invalid inner partition")
        cuts = tune([r for r in rows if r.id not in held], base, scores)
        fold_cuts.append(cuts)
        for k in held:
            nested[k] = {t: item for t, item in focused[k].items() if item[1] >= cuts[t]}
    return broad, focused, nested, fold_cuts, transfer, transfer_narrow


def save(name, records):
    with (DEST / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    stats, changes, scores = [], [], []
    report = {}
    for split, rows, pools, raw in datasets():
        services = [r for r in rows if r.vertical == "Services"]
        base = apply(rows, raw, pools)
        if split != "fit_reader" and base != check_submission(OUTPUT / f"{split}.csv", rows):
            raise ValueError("Regenerate the standard predictions with pipeline.ensemble")
        before = evaluate(rows, base)
        wide, narrow, original = options(services, base, pools)
        if split == "fit_reader":
            examples = training(services)
            extra = training(r for r in rows if r.vertical != "Services")
            pooled = {t: examples[t] + extra[t] for t in TASKS}
            broad, focused, nested, fold_cuts, transfer, transfer_narrow = crossfit(
                services, base, wide, narrow, examples, pooled)
            cuts = tune(services, base, focused)
            models = fit_models(examples, set(wide))
            shared = fit_models(pooled, {r.id for r in rows})
            for name, data in (("training", examples), ("pooled", pooled)):
                report[name] = {
                    task: dict(chats=len({k for k, _, _ in items}), labels=Counter(y for _, _, y in items))
                    for task, items in data.items()
                }
            report["thresholds"] = cuts
            report["outer_thresholds"] = fold_cuts
            print("Train only", report, flush=True)
        else:
            broad, focused = estimate(models, wide), estimate(models, narrow)
            transfer, transfer_narrow = estimate(shared, wide), estimate(shared, narrow)
        report[split] = {"base": before, "combined": {}}
        print(split, before["Services"], before["macro_f1"], flush=True)
        zero = dict.fromkeys(TASKS, 0.)
        modes = {
            "original": (original, FIXED),
            "wide_only": (broad, zero),
            "wide_model": (broad, FIXED),
            "narrow_only": (focused, zero),
            "narrow_model": (focused, FIXED),
            "narrow_tuned": (nested, zero) if split == "fit_reader" else (focused, cuts),
            "pooled_wide": (transfer, FIXED),
            "pooled_narrow": (transfer_narrow, FIXED),
        }
        for r in services:
            for scope, results in (("wide", broad), ("narrow", focused),
                                   ("pooled_wide", transfer), ("pooled_narrow", transfer_narrow)):
                for task, (value, score) in results[r.id].items():
                    scores.append(dict(split=split, scope=scope, chat_id=r.id, task=task, score=score,
                                       old=base[r.id], proposed=value, target=r.target))
        for mode, (results, thresholds) in modes.items():
            for task in (*TASKS, "all"):
                selected = TASKS if task == "all" else (task,)
                pred = predict(base, results, thresholds, selected)
                change = compare(rows, base, pred, before)
                svc = counts(services, pred)
                stats.append(dict(split=split, mode=mode, task=task, base_f1=before["Services"]["f1"],
                                  f1=svc["f1"], delta_f1=change["Services"], base_macro=before["macro_f1"],
                                  **{k: change[k] for k in ("macro", "delta", "changed", "fixed", "broken", "other")}))
                for r in services:
                    if pred[r.id] != base[r.id]:
                        changes.append(dict(split=split, mode=mode, task=task, chat_id=r.id,
                                            old=base[r.id], new=pred[r.id], target=r.target))
                if task == "all":
                    report[split]["combined"][mode] = dict(services=svc, macro=change["macro"],
                                                            interval=paired(rows, base, pred))
                    print(mode, round(svc["f1"], 5), round(change["macro"], 5),
                          change["fixed"], change["broken"], change["other"], flush=True)
    save("metrics.csv", stats)
    save("scores.csv", scores)
    save("changes.csv", changes)
    (DEST / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
