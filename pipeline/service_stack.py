"""Fit candidate rankers on labeled data and compare full replacement with selective edits."""
import csv

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from price.data import NONE
from .stack_data import CORE, DEST

SPLITS = ("fit_reader", "cal", "val")


def model(kind):
    if kind == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(iterations=150, depth=5, learning_rate=.08, l2_leaf_reg=3.,
                                  random_seed=72, thread_count=4, verbose=False, allow_writing_files=False)
    if kind == "linear":
        return LogisticRegression(C=.5, max_iter=500, solver="liblinear", random_state=72)
    if kind == "trees":
        return HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=7, min_samples_leaf=15,
                                              learning_rate=.1, l2_regularization=2.,
                                              early_stopping=False, random_state=72)
    if kind == "mlp":
        return MLPClassifier(hidden_layer_sizes=(16,), alpha=.5, batch_size=128,
                             max_iter=200, tol=.0002, random_state=72)
    raise ValueError(kind)


def load(split):
    if split not in SPLITS:
        raise ValueError("Labeled splits only")
    with np.load(DEST / f"{split}.npz", allow_pickle=False) as archive:
        return dict(archive)


def fit_predict(kind, matrix, training, inputs):
    """Keep all five candidates of a chat together in each fold."""
    valid = training["valid"]
    gold = training["y"][:, None]
    target = (training["words"] == gold) & (gold != NONE)
    held = np.zeros(valid.shape)
    covered = np.zeros(len(valid), int)
    results = [np.zeros(v.shape[:2]) for v in inputs]
    folds = StratifiedKFold(5, shuffle=True, random_state=72)
    for fit, ids in folds.split(valid, training["y"] != NONE):
        classifier = model(kind)
        mask = valid[fit]
        classifier.fit(matrix[fit][mask], target[fit][mask])
        held[ids] = classifier.predict_proba(matrix[ids].reshape(-1, matrix.shape[-1]))[:, 1].reshape(
            len(ids), valid.shape[1])
        covered[ids] += 1
        for scores, x in zip(results, inputs, strict=True):
            scores += classifier.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(scores.shape)/5
    if not (covered == 1).all():
        raise ValueError("Invalid cross-fit")
    return [held, *results]


def actions(data, prob):
    """Direct mode always redecides. Other modes preserve decisions already changed by rules."""
    old, valid, words = data["baseline"], data["valid"], data["words"]
    if prob.shape != valid.shape or not np.isfinite(prob).all():
        raise ValueError("Incompatible scores")
    p = np.where(valid, prob, -1.)
    best = p.max(axis=1)
    chosen = words[np.arange(len(p)), p.argmax(axis=1)]
    free = ~data["protected"]
    add = (old == NONE) & (best >= .8) & free
    reject = (old != NONE) & (best < .1) & free & ((words == old[:, None]) & valid).any(axis=1)
    return dict(direct=np.where(best >= .4, chosen, NONE), add=np.where(add, chosen, old),
                drop=np.where(reject, NONE, old),
                selective=np.where(reject, NONE, np.where(add, chosen, old)))


def measure(data, pred):
    ref, y = data["baseline"], data["y"]
    p = pred != NONE
    positives = (y != NONE).sum()
    correct = ((pred == y) & p).sum()
    f1 = 2*correct/max(1, p.sum()+positives)
    old = 2*((ref == y) & (y != NONE)).sum()/max(1, (ref != NONE).sum()+positives)
    change = pred != ref
    return dict(f1=f1, macro=float(data["other"])+f1/4, delta=(f1-old)/4,
                changed=change.sum(), fixed=(change & (pred == y)).sum(),
                broken=(change & (ref == y)).sum(), exact=correct, issued=p.sum())


def experiment(inputs, splits, name, matrices, report):
    predictions = []
    for kind in ("linear", "trees", "mlp", "average"):
        if kind == "average":
            scores = [np.mean(parts, axis=0) for parts in zip(*predictions, strict=True)]
        else:
            scores = fit_predict(kind, matrices[0], inputs[0], matrices[1:])
            predictions.append(scores)
        for split, data, probabilities in zip(splits, inputs, scores, strict=True):
            for mode, pred in actions(data, probabilities).items():
                r = dict(split=split, features=name, model=kind, mode=mode, **measure(data, pred))
                report.append(r)
                if mode == "selective":
                    print(split, name, kind, round(r["macro"], 5), r["fixed"], r["broken"], flush=True)
    return scores


def main():
    inputs = [load(s) for s in SPLITS]
    report = [dict(split=s, features="final", model="reference", mode="unchanged",
                   **measure(d, d["baseline"])) for s, d in zip(SPLITS, inputs, strict=True)]
    raw = [d["x"] for d in inputs]
    experiment(inputs, SPLITS, "reader", [x[:, :, :len(CORE)] for x in raw], report)
    role_scores = experiment(inputs, SPLITS, "roles", raw, report)
    # Verifier logits are held out only on cal and val. Fit the last model on cal.
    full = [np.dstack((d["x"], d["extra"], p)) for d, p in zip(inputs[1:], role_scores[1:], strict=True)]
    experiment(inputs[1:], SPLITS[1:], "verifier", full, report)
    with (DEST / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
