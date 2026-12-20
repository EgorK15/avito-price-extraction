"""Compare compact and full candidate descriptions on identical splits."""
import csv

import numpy as np
from threadpoolctl import threadpool_limits

from .service_stack import SPLITS, experiment, load
from .stack_data import CORE, DEST, ROLE

SETS = {
    "scores": CORE[:4],
    "compact": (*CORE[:4], "neural_acceptable", "linear"),
    "context": CORE,
    "context_linear": (*CORE, *ROLE[2:6]),
    "context_neural": (*CORE, *ROLE[:2], *ROLE[6:]),
    "collapsed": (*CORE, *ROLE[:6]),
    "all": (*CORE, *ROLE),
}


def select(x, names):
    vocabulary = CORE + ROLE
    if x.shape[-1] != len(vocabulary) or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("Check feature order")
    return np.take(x, [vocabulary.index(name) for name in names], axis=2)


def main():
    inputs = [load(s) for s in SPLITS]
    report = []
    for label, names in SETS.items():
        print(label, len(names), flush=True)
        values = [select(x["x"], names) for x in inputs]
        experiment(inputs, SPLITS, label, values, report)
    with (DEST / "feature_ablation.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
