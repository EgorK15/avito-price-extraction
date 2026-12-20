"""Ablate old and new role probabilities on the same candidate pools and decisions."""
import csv
import json
from collections import Counter
from dataclasses import replace
from statistics import median

import numpy as np
from sklearn.metrics import f1_score

from price.data import NONE, check_submission
from price.local_check import ambiguous
from price.meaning import NUM, mention
from price.metrics import counts, evaluate
from price.role_score import PRIOR
from price.run import dump, file_hash
from price.service_context import PRICE
from price.service_intent import TASKS, contexts
from . import roles
from .ensemble import panel
from .evaluate_rules import compare, datasets, paired
from .paths import DATA, OUTPUT, READER, ROLES
from .postprocess import apply
from .service_experiment import FIXED, options, partitions, predict
from .service_numbers import DEST, LABELS, annotations, numbers
from .service_retrain import NON_PRICE, VALID, agreement
from .service_transformer import CLASSES, ROOT, key, services

LINEAR = ("rich_weak", "multiclass", "rich_semantic")
# Provider quotes (new G) are reported prices. Rejections and finance get the full penalty.
OLD_WEIGHTS = dict(zip(roles.CLASSES, PRIOR, strict=True))
WEIGHTS = np.array([OLD_WEIGHTS.get(c, -1.) for c in CLASSES])
WEIGHTS[CLASSES.index("G")] = OLD_WEIGHTS["E"]


def read_fold(folder, allowed):
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    meta = info["metadata"]
    path = folder / "predictions.jsonl"
    if (meta["classes"] != list(CLASSES) or meta["labels"] != file_hash(LABELS)
            or info["digest"] != file_hash(path)
            or any(meta[s] != file_hash(DATA / f"{s}.csv") for s in ("train", "val"))):
        raise ValueError(f"Incompatible role predictions in {folder}")
    results = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        k = tuple(x["key"])
        if k in results or (allowed is not None and k[0] not in allowed):
            raise ValueError("Unexpected held-out chat")
        for p, n in [(x["prior"], len(roles.CLASSES)), (x["scores"], len(CLASSES))]:
            if p is not None and (len(p) != n or min(p) < 0 or not np.isclose(sum(p), 1.)):
                raise ValueError("Invalid role probabilities")
        results[k] = (x["prior"], x["scores"])
    if len(results) != info["rows"]:
        raise ValueError("Incomplete fold")
    return results


def neural_scores(corpus, split, full):
    if split == "fit_reader":
        data = {}
        for i, held in enumerate(partitions(corpus)):
            data.update(read_fold(ROOT / f"fold_{i}", held))
    else:
        keys = {r.id for r in corpus}
        data = {k: v for k, v in full.items() if k[0] in keys}
    if set(data) != {key(r, m) for r in corpus for m in numbers(r)}:
        raise ValueError("Mismatched role positions")
    return data


def locate(row):
    for c in contexts(row):
        yield replace(c, features=dict(c.features, span=(c.message, c.start, c.end)))


def probability(pair, task, *, prior=False):
    """The eight-class G meant non-price. In the new vocabulary G means provider price."""
    scores = pair[0 if prior else 1]
    classes = roles.CLASSES if prior else CLASSES
    accepted = ("G" if prior else NON_PRICE) if task == "list_index" else VALID
    return sum(p for c, p in zip(classes, scores, strict=True) if c in accepted)


def decision_scores(groups, data, *, prior=False):
    result = {}
    for cid, tasks in groups.items():
        result[cid] = {}
        for task, (value, positions) in tasks.items():
            score = min(probability(data[cid, *f["span"]], task, prior=prior) for f in positions)
            result[cid][task] = (value, score)
    return result


def direct_options(row, pool, data, *, prior=False):
    by_start = {(m.message, m.start): m for m in numbers(row) if not m.seller}
    for c in pool[:5]:
        m = by_start.get((c.message, c.start))
        if m is None or m.end > c.end or not PRICE.fullmatch(c.text):
            continue
        yield c.text, probability(data[key(row, m)], "price_reply", prior=prior)


def direct(row, pool, data, *, prior=False):
    """First complete numeric candidate with sufficient role mass, no downstream ensemble."""
    opts = direct_options(row, pool, data, prior=prior)
    return next((value for value, p in opts if p >= .5), NONE)


def direct_errors(rows, pools, data, pred, *, prior=False):
    """Attribute each missed exact target once. Use gold only after the decision."""
    errors = dict(hit=0, absent=0, ineligible=0, rejected=0, outranked=0)
    same_number = 0
    for r in rows:
        if not r.positive:
            continue
        guess = pred[r.id]
        pool = pools[r.id][:5]
        scores = dict(direct_options(r, pool, data, prior=prior))
        if guess == r.target:
            reason = "hit"
        elif not any(c.text == r.target for c in pool):
            reason = "absent"
        elif r.target not in scores:
            reason = "ineligible"
        elif scores[r.target] < .5:
            reason = "rejected"
        else:
            reason = "outranked"
        errors[reason] += 1
        digits = NUM.findall(r.target)
        if guess != r.target and len(digits) == 1 and NUM.findall(guess) == digits:
            same_number += 1
    return dict(**errors, wrong_same_digits=same_number)


def inside_ensemble(split, rows, data, raw):
    """Ablate only the Services role term in the frozen ensemble on cal and val."""
    if split not in ("cal", "val"):
        raise ValueError("The complete ensemble is unavailable on the training folds")
    features = panel(split, rows)
    held = split == "cal"
    with np.load(READER / f"{split}.npz", allow_pickle=False) as reader:
        if reader["ids"].tolist() != [r.id for r in rows]:
            raise ValueError("Reader alignment")
        x = reader["scores"].astype(float)
    if features.predict(x, held) != raw:
        raise ValueError("Ensemble does not reproduce the stored predictions")
    with np.load(ROLES / f"{split}.npz", allow_pickle=False) as old:
        probabilities = dict(zip(old["keys"], old["prob"], strict=True))
    removed = features.offsets.copy()
    updated = features.offsets.copy()
    used = missing = 0
    for i, row in enumerate(rows):
        group = features.pools[row.id]
        if row.vertical != "Services" or not ambiguous(group):
            continue
        for j, candidate in enumerate(group):
            m = mention(row, candidate)
            if m is None:
                continue
            removed[i, j] -= 4 * (probabilities[m.key] @ PRIOR)
            k = key(row, m)
            if k not in data:
                # Neutral evidence where the two tokenizers disagree on a written amount.
                updated[i, j] = removed[i, j]
                missing += 1
                continue
            updated[i, j] = removed[i, j] + 4 * (np.asarray(data[k][1]) @ WEIGHTS)
            used += 1
    variants = {}
    for name, offsets in (("without_role", removed), ("replace_role", updated)):
        scores = replace(features, offsets=offsets).predict(x, held)
        variants[name] = apply(rows, scores, features.pools)
    return variants, dict(replaced=used, missing=missing)


def controls(split, base, groups, wide):
    suffix = "_wide" if wide else ""
    lookup = {name + suffix: name for name in LINEAR}
    result = {name: {k: {} for k in groups} for name in LINEAR}
    with (DEST / "scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            if record["split"] != split or record["mode"] not in lookup:
                continue
            k, t = record["chat_id"], record["task"]
            group = result[lookup[record["mode"]]][k]
            if t in group or record["old"] != base[k] or groups[k][t][0] != record["proposed"]:
                raise ValueError("Regenerate pipeline.service_retrain scores")
            group[t] = record["proposed"], float(record["score"])
    if any(v[k].keys() != tasks.keys() for v in result.values() for k, tasks in groups.items()):
        raise ValueError("Missing classifier scores")
    return result


def combine(price, linear, neural, semantic):
    """Each classifier can vote only for the same task and exact string."""
    majority = {}
    for k, group in price.items():
        majority[k] = {}
        for t, (value, p) in group.items():
            a, b = linear[k][t], neural[k][t]
            if a[0] != value or b[0] != value:
                raise ValueError("Mismatched choices")
            majority[k][t] = value, median((p, a[1], b[1]))
    two = agreement(price, linear)
    three = agreement(two, neural)
    return dict(price=price, linear=linear, semantic=semantic, neural=neural, previous=two,
                neural_price=agreement(neural, price), neural_linear=agreement(neural, linear),
                neural_semantic=agreement(neural, semantic), unanimous=three,
                four=agreement(three, semantic), majority=majority)


def diagnostics(split, rows, data, labels, confusion):
    output = []
    for side in (False, True):
        group = [(labels[r.messages][m.message, m.start, m.end], data[key(r, m)])
                 for r in rows for m in numbers(r) if m.seller == side]
        gold = [y for y, _ in group]
        predicted = [CLASSES[np.argmax(p)] for _, (_, p) in group]
        actor = "seller" if side else "buyer"
        confusion.update((split, actor, y, z) for y, z in zip(gold, predicted))
        correct = sum(a == b for a, b in zip(gold, predicted))
        output.append(dict(split=split, side=actor, task="role17", model="neural",
                           n=len(group), correct=correct, accuracy=correct / len(group),
                           f1=f1_score(gold, predicted, average="macro", zero_division=0)))
        if not side:
            common = [(y, p) for y, p in group if p[0] is not None]
            for prior in (True, False):
                for task, valid in (("offer", VALID), ("non_price", NON_PRICE)):
                    true = [y in valid for y, _ in common]
                    answer = [probability(p, "list_index" if task == "non_price" else "price_reply",
                                          prior=prior) >= .5 for _, p in common]
                    correct = sum(a == b for a, b in zip(true, answer))
                    output.append(dict(split=split, side=actor, task=task, model="prior" if prior else "neural",
                                       n=len(common), correct=correct, accuracy=correct / len(common),
                                       f1=f1_score(true, answer, zero_division=0)))
    return output


def save(name, lines):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)


def main():
    report, metrics, errors, checks, traces = {}, [], [], [], []
    confusion = Counter()
    labels = annotations()
    full = read_fold(ROOT / "full", None)
    for split, rows, pools, raw in datasets():
        corpus = services(rows)
        data = neural_scores(corpus, split, full)
        if split != "val":
            checks.extend(diagnostics(split, corpus, data, labels, confusion))
        base = apply(rows, raw, pools)
        if split != "fit_reader" and base != check_submission(OUTPUT / f"{split}.csv", rows):
            raise ValueError("Run pipeline.ensemble with default settings")
        before = evaluate(rows, base)
        wide, narrow, _ = options(corpus, base, pools, extract=locate)
        report[split] = dict(base=before, combined={}, coverage={}, direct={})
        ready = {}
        if split != "fit_reader":
            ready, info = inside_ensemble(split, rows, data, raw)
            report[split]["ensemble"] = info
        for name in ("direct", "direct_prior"):
            prior = name == "direct_prior"
            ready[name] = base | {r.id: direct(r, pools[r.id], data, prior=prior) for r in corpus}
            report[split]["direct"][name] = direct_errors(corpus, pools, data, ready[name], prior=prior)
        for scope, groups in (("narrow", narrow), ("wide", wide)):
            report[split]["coverage"][scope] = dict(
                eligible=sum(bool(g) for g in groups.values()),
                fixable=sum(base[r.id] != r.target and any(value == r.target for value, _ in groups[r.id].values())
                            for r in corpus))
            control = controls(split, base, groups, scope == "wide")
            old = decision_scores(groups, data, prior=True)
            neural = decision_scores(groups, data)
            variants = combine(control["rich_weak"], control["multiclass"], neural, control["rich_semantic"])
            variants["prior"] = old
            previous = predict(base, variants["previous"], FIXED)
            previous_eval = evaluate(rows, previous)
            for k, group in neural.items():
                for task, (value, p) in group.items():
                    traces.append(dict(split=split, scope=scope, chat_id=k, task=task, value=value,
                                       old=base[k], neural=p, prior=old[k][task][1],
                                       price=variants["price"][k][task][1], linear=variants["linear"][k][task][1]))
            if scope == "narrow":
                variants.update(dict.fromkeys(ready))
            for mode, scores in variants.items():
                section = scope if scores is not None else "global"
                for task in ((*TASKS, "all") if scores is not None else ("all",)):
                    if scores is None:
                        pred = ready[mode]
                    else:
                        pred = predict(base, scores, FIXED, TASKS if task == "all" else (task,))
                    changes = compare(rows, base, pred, before)
                    svc = counts(corpus, pred)
                    metrics.append(dict(split=split, scope=section, mode=mode, task=task,
                                        f1=svc["f1"], macro=changes["macro"], delta=changes["delta"],
                                        vs_previous=changes["macro"] - previous_eval["macro_f1"],
                                        **{k: changes[k] for k in ("changed", "fixed", "broken", "other")}))
                    if task != "all":
                        continue
                    for r in corpus:
                        if pred[r.id] != base[r.id]:
                            errors.append(dict(split=split, scope=section, mode=mode, chat_id=r.id,
                                               old=base[r.id], new=pred[r.id], target=r.target))
                    report[split]["combined"][section + "_" + mode] = dict(
                        services=svc, macro=changes["macro"], interval=paired(rows, base, pred),
                        compared=compare(rows, previous, pred, previous_eval),
                        vs_previous_interval=paired(rows, previous, pred))
                    if scope == "narrow":
                        print(split, mode, round(svc["f1"], 5), round(changes["macro"], 5),
                              changes["fixed"], changes["broken"], changes["other"], flush=True)
    save("metrics.csv", metrics)
    save("changes.csv", errors)
    save("roles.csv", checks)
    save("role_confusion.csv", [dict(split=s, side=t, role=g, predicted=p, count=n)
                                for (s, t, g, p), n in sorted(confusion.items())])
    save("scores.csv", traces)
    dump(ROOT / "summary.json", report)


if __name__ == "__main__":
    main()
