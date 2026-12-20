"""Use the ranking verifier by itself or in the frozen ensemble on cal and val."""
import csv
from dataclasses import replace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from price.data import NONE, check_submission
from price.metrics import evaluate
from .ensemble import panel
from .evaluate_rules import compare
from .finalize import DEST as FINAL, check_context, fit_services, variants
from .listwise_service import DEST
from .paths import OUTPUT, READER, dataset
from .postprocess import apply


def standalone(rows, pools, logits):
    results = {}
    for r, scores in zip(rows, logits, strict=True):
        group = pools[r.id]
        best = int(np.argmax(scores[:len(group)])) if group else None
        results[r.id] = group[best].text if best is not None and scores[best] >= 0 else NONE
    return results


def evaluate_split(split, models):
    if split not in ("cal", "val"):
        raise ValueError("Held-out evaluation only")
    rows = dataset(split)
    original = panel(split, rows)
    services = [r for r in rows if r.vertical == "Services"]
    mask = np.array([r.vertical == "Services" for r in rows])
    with np.load(READER / f"{split}.npz", allow_pickle=False) as src:
        if src["ids"].tolist() != [r.id for r in rows]:
            raise ValueError("Reader alignment")
        x = src["scores"].astype(float)
    raw = original.predict(x, held=split == "cal")
    if raw != check_submission(OUTPUT / f"{split}_base.csv", rows):
        raise ValueError("Unexpected baseline")
    final = check_submission(FINAL / f"{split}.csv", rows)
    before = evaluate(rows, final)
    pools = original.pools

    def finish(pred):
        base = apply(services, pred, pools)
        context = check_context(services, pools, base, models)
        results = variants(services, pools, base, context)["final"]
        return final | {r.id: results[r.id] for r in services}

    if finish(raw) != final:
        raise ValueError("Finalization did not reproduce the reference")
    for epoch in (1, 2):
        with np.load(DEST / f"{split}_{epoch}.npz", allow_pickle=False) as saved:
            if saved["ids"].tolist() != [r.id for r in services]:
                raise ValueError("Candidate order")
            values = saved["scores"]
        outputs = dict(direct=final | standalone(services, pools, values))
        for weight, key in ((.5, "blend"), (1., "replace")):
            updated = original.verifier.copy()
            updated[mask] = (1-weight)*updated[mask] + weight*values
            scores = replace(original, verifier=updated).predict(x, held=split == "cal")
            outputs[key] = finish(scores)
        for mode, pred in outputs.items():
            summary = compare(rows, final, pred, before)
            summary["f1"] = evaluate(rows, pred)["Services"]["f1"]
            yield dict(split=split, epoch=epoch, mode=mode, **summary)


def main():
    torch.set_num_threads(3)
    models = fit_services()
    report = []
    for split in ("cal", "val"):
        for row in evaluate_split(split, models):
            report.append(row)
            print(row, flush=True)
    with (DEST / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
