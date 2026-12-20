"""Optional CatBoost control on the exact same candidate features and folds."""
import csv

import numpy as np
from threadpoolctl import threadpool_limits

from .service_stack import SPLITS, actions, fit_predict, load, measure
from .stack_ablation import SETS, select
from .stack_data import DEST


def main():
    inputs = [load(s) for s in SPLITS]
    report = []
    signal = []
    for label in (*SETS, "verifier"):
        if label == "verifier":
            splits, parts = SPLITS[1:], inputs[1:]
            matrices = [np.dstack((d["x"], d["extra"], p)) for d, p in zip(parts, signal, strict=True)]
        else:
            splits, parts = SPLITS, inputs
            matrices = [select(x["x"], SETS[label]) for x in inputs]
        scores = fit_predict("catboost", matrices[0], parts[0], matrices[1:])
        if label == "all":
            signal = scores[1:]
        for split, data, p in zip(splits, parts, scores, strict=True):
            for mode, pred in actions(data, p).items():
                r = dict(split=split, features=label, size=matrices[0].shape[-1], mode=mode,
                         **measure(data, pred))
                report.append(r)
                if mode == "direct" or (mode == "selective" and r["changed"]):
                    print(split, label, mode, round(r["macro"], 5), r["fixed"], r["broken"], flush=True)
    with (DEST / "catboost.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
