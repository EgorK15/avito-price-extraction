"""Out-of-fold candidate features for Services. Reads labeled splits only."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from price.data import NONE, check_submission
from price.filters import inspect
from price.fusion import CONTEXT, local_features
from price.metrics import evaluate
from price.service_intent import TASKS, fit_models, training
from .ensemble import K, panel
from .evaluate_rules import datasets
from .finalize import DEST as FINAL, check_context, variants
from .paths import READER
from .postprocess import apply
from .service_experiment import partitions
from .service_neural_eval import ROOT, neural_scores, read_fold
from .service_numbers import ROLES, annotations, numbers
from .service_retrain import VALID, all_examples, rich, role_heads, train_roles

DEST = Path("runs/service_stack")
CORE = ("score", "gap", "rank", "top", "whole", "starts", "ends", *CONTEXT)
ROLE = ("aligned", "neural_acceptable", "linear", *TASKS, *ROLES)
EXTRA = ("adjusted", "verifier", "margin", "verifier_gap")


def anchor(candidate, spans):
    """Partial spans inherit their mention's role, while boundaries stay explicit features."""
    for m in spans:
        if m.message == candidate.message and m.start < candidate.end and m.end > candidate.start:
            return m.message, m.start, m.end
    return None


def role_features(rows, data, price, classifier):
    inputs = []
    for row in rows:
        chat = replace(row, target=None, id="")
        for c in rich(chat, mentions=list(numbers(chat))):
            if not chat.messages[c.message][0]:
                inputs.append((row.id, c))
    features = [c.features for _, c in inputs]
    linear = classifier.predict_proba(features)
    keep = [i for i, label in enumerate(classifier.classes_) if label in VALID]
    probability = linear[:, keep].sum(1)
    coarse = {t: price[t].predict_proba(features)[:, 1] for t in TASKS}
    out = {}
    for j, (cid, m) in enumerate(inputs):
        k = cid, m.message, m.start, m.end
        scores = data[k][1]
        task_scores = [coarse[t][j] if t in m.groups else -.5 for t in TASKS]
        out[k] = [1., sum(scores[:3]), probability[j], *task_scores, *scores]
    return out


def base_features(row, group, roles):
    spans = [m for m in numbers(row) if not m.seller]
    texts = [c.text for c in group]
    local = local_features(row, group, texts)
    for j, c in enumerate(group):
        where = anchor(c, spans)
        vector = roles[(row.id, *where)] if where else np.zeros(len(ROLE))
        left, right = (where[1], where[2]) if where else (-1, -1)
        other = max((x.score for i, x in enumerate(group) if i != j), default=c.score-15)
        flags = inspect(row, c)
        values = [np.clip(c.score, -25, 25)/5, np.clip(c.score-other, -15, 15)/5,
                  j/4, j == 0, c.start <= left and c.end >= right, c.start == left,
                  c.end == right, *local[j], *vector]
        yield c.text, not (flags.units or flags.refusal), values


def extra_features(split, rows, services, pools):
    if split not in ("cal", "val"):
        raise ValueError("No held-out verifier for fit")
    group = panel(split, rows)
    with np.load(READER / f"{split}.npz", allow_pickle=False) as reader:
        if reader["ids"].tolist() != [r.id for r in rows]:
            raise ValueError("Mismatched reader scores")
        adjusted = reader["scores"].astype(float)
    margin = group.base(adjusted)
    out = np.zeros((len(services), K, len(EXTRA)))
    index = {r.id: i for i, r in enumerate(rows)}
    for i, row in enumerate(services):
        if pools[row.id] != group.pools[row.id]:
            raise ValueError("Candidate order changed")
        n = index[row.id]
        verifier = group.verifier[n, :len(pools[row.id])]
        for j, v in enumerate(verifier):
            rival = max((x for k, x in enumerate(verifier) if k != j), default=v-15)
            out[i, j] = adjusted[n, j], v, margin[n, j], v-rival
    return np.clip(out, -25, 25)/5


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    labels = annotations()
    full = read_fold(ROOT / "full", None)
    for split, rows, pools, raw in datasets():
        services = [r for r in rows if r.vertical == "Services"]
        keys = {r.id for r in services}
        data = neural_scores(services, split, full)
        base = apply(rows, raw, pools)
        context = base.copy()
        vectors = {}
        if split == "fit_reader":
            train_keys = keys
            items = all_examples(services, labels)
            examples = training(services, extract=rich)
        elif keys & train_keys:
            raise ValueError("Held-out chat seen in training")
        groups = partitions(services) if split == "fit_reader" else [keys]
        for i, held in enumerate(groups):
            allowed = train_keys - held
            if split != "val":
                classifier = train_roles(items, allowed)
                price = fit_models(examples, allowed)
            subset = [r for r in services if r.id in held]
            local = {r.id: base[r.id] for r in subset}
            context.update(check_context(subset, pools, local, (price, role_heads(classifier))))
            vectors.update(role_features(subset, data, price, classifier))
            print(split, i, len(subset), len(vectors), flush=True)
        reference = variants(rows, pools, base, context)["final"]
        if split != "fit_reader" and reference != check_submission(FINAL / f"{split}.csv", rows):
            raise ValueError("Final predictions differ")
        x = np.zeros((len(services), K, len(CORE)+len(ROLE)))
        mask = np.zeros(x.shape[:2], dtype=bool)
        text = [[NONE]*K for _ in services]
        for i, row in enumerate(services):
            for j, (word, valid, values) in enumerate(base_features(row, pools[row.id], vectors)):
                text[i][j], mask[i, j], x[i, j] = word, valid, values
        extras = {} if split == "fit_reader" else dict(extra=extra_features(split, rows, services, pools))
        stats = evaluate(rows, reference)
        print(split, stats["macro_f1"], stats["Services"], "valid", mask.sum(), flush=True)
        np.savez_compressed(DEST / f"{split}.npz", x=x, valid=mask, words=np.asarray(text),
                            y=[r.target for r in services], baseline=[reference[r.id] for r in services],
                            protected=[raw[r.id] != reference[r.id] for r in services],
                            other=stats["macro_f1"] - stats["Services"]["f1"]/4, **extras)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        build()
