"""Compare weak and semantic supervision on the same held-out Services chats."""
from collections import Counter
import csv
from dataclasses import replace
import json
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from price.data import check_submission, read_chats
from price.metrics import counts, evaluate
from price.service_intent import TASKS, contexts, estimate, fit_models, training
from price.service_context import normalize
from .evaluate_rules import compare, datasets, paired
from .paths import DATA, OUTPUT
from .postprocess import apply
from .service_experiment import FIXED, crossfit, options, partitions, predict, tune
from .service_numbers import DEST, ROLES, annotations, numbers, source

VALID = "ABC"
NON_PRICE = "IJKLMNT"
TOPICS = {
    "spec": r"градус|температур|°|мощност|нагрев|давлен|размер|площад|метраж|диаметр|высот|длин|ширин|пробег|вес|объем",
    "calendar": r"когда|дат[ауые]|число|час|минут|год|недел|месяц|срок|сегодня|завтра|врем",
    "quantity": r"количеств|сколько (?:штук|человек|комнат|гостей|раз)|скольких|тираж|сколько вас",
    "money": r"бюджет|сумм|ден[ье]г|цен[ауые]|стоимост|руб|₽|предложи|дорог|дешев|оплат|платить|финанс",
    "resale": r"выкуп|покупае|продать|прода[юм]|скупк|сколько хотите|заберет|сдать|отдам|разбор",
    "expense": r"скидк|сброс|платеж|доставк|аванс|предоплат|кредит|долг|взнос|залог|доплат",
}
TOPICS = {k: re.compile(v) for k, v in TOPICS.items()}


def rich(row, *, mentions=None):
    """Features from text alone. No teacher calls or gold roles at inference time."""
    text = [normalize(m) for _, m in row.messages]
    for ctx in contexts(row, mentions=mentions):
        i = ctx.message
        side, raw = row.messages[i]
        left, right = normalize(raw[:ctx.start])[-55:], normalize(raw[ctx.end:])[:45]
        previous = next((text[j][-140:] for j in range(i - 1, -1, -1)
                         if text[j] and row.messages[j][0] != side), "")
        local = left + " " + right
        f = dict(ctx.features, seller=side, written=not ctx.number[0].isdigit())
        for name, regex in TOPICS.items():
            f["near_" + name] = bool(regex.search(local))
            f["previous_" + name] = bool(regex.search(previous))
            f["short_" + name] = f["short"] and f["previous_" + name]
        f["technical_limit"] = f["bound"] and (f["previous_spec"] or f["near_spec"])
        f["price_limit"] = f["bound"] and (f["previous_money"] or f["near_money"])
        f["calendar_separator"] = bool(re.search(r"\d:$", left) or re.match(r":\d", right))
        f["dimension"] = bool(re.search(r"\d\s*[хx×*]$", left) or re.match(r"[хx×*]\s*\d", right))
        f["percent"] = right.startswith("%")
        for name, words in (("before", left.split()[-2:][::-1]), ("after", right.split()[:2])):
            for j, word in enumerate(words):
                stem = re.sub("[^а-яa-z]", "", word)[:5]
                if stem:
                    f[f"{name}_{j}_{stem}"] = .5
        yield replace(ctx, features=f)


def semantic_examples(rows, index, extract, *, audit=None):
    """Use all role-annotated numeric candidates in each task, including losing offers."""
    data = {t: [] for t in TASKS}
    for r in rows:
        labels = index[r.messages]
        for c in extract(replace(r, id="", target=None)):
            label = labels[c.message, c.start, c.end]
            for task in c.groups:
                y = label in (NON_PRICE if task == "list_index" else VALID)
                if audit is not None:
                    audit[task].append(None if label == "H" else int(y))
                if label != "H":
                    data[task].append((r.id, c.features, int(y)))
    return data


def all_examples(rows, index):
    items = []
    for r in rows:
        clean = replace(r, id="", target=None)
        for c in rich(clean, mentions=list(numbers(clean))):
            role = index[r.messages][c.message, c.start, c.end]
            items.append((r.id, c.features, role))
    return items


def train_roles(items, keys):
    x, y = zip(*[(f, y) for k, f, y in items if k in keys])
    model = make_pipeline(DictVectorizer(), OneVsRestClassifier(
        LogisticRegression(C=1., max_iter=500, solver="liblinear", random_state=72)))
    return model.fit(list(x), y)


class RoleScore:
    """Map probabilities over all semantic roles to the relevant decision."""
    def __init__(self, model, positive):
        self.model = model
        self.columns = [i for i, c in enumerate(model.classes_) if c in positive]

    def predict_proba(self, x):
        p = self.model.predict_proba(x)[:, self.columns].sum(axis=1)
        return np.column_stack((1. - p, p))


def role_heads(model):
    return {t: RoleScore(model, NON_PRICE if t == "list_index" else VALID) for t in TASKS}


def agreement(price, roles):
    """Keep the same proposed value only when both scores pass the shared cutoff."""
    result = {}
    for key, group in price.items():
        result[key] = {}
        for task, (value, p) in group.items():
            other = roles[key].get(task)
            if other and value == other[0]:
                result[key][task] = (value, min(p, other[1]))
    return result


def diagnostic(items, keys, model, split):
    part = [(f, y) for k, f, y in items if k in keys]
    predicted = model.predict([f for f, _ in part])
    return Counter((split, "seller" if f["seller"] else "buyer", y, z)
                   for (f, y), z in zip(part, predicted))


def train_binary(rows, base, wide, narrow, index, extract):
    audit = {t: [] for t in TASKS}
    examples = semantic_examples(rows, index, extract, audit=audit)
    weak = training(rows, extract=extract)
    differences = {t: Counter("ignored" if new is None else f"{old}_to_{new}"
                              for (_, _, old), new in zip(weak[t], audit[t], strict=True)) for t in TASKS}
    broad, focused, nested, fold_cuts, weak_wide, weak_narrow = crossfit(
        rows, base, wide, narrow, examples, weak)
    keys = set(wide)
    models = fit_models(examples, keys), fit_models(weak, keys)
    cuts = tune(rows, base, focused)
    stats = dict(thresholds=cuts, fold_thresholds=fold_cuts, label_changes=differences,
                 train={t: Counter(y for _, _, y in examples[t]) for t in TASKS})
    scores = dict(weak=weak_narrow, weak_wide=weak_wide, semantic=focused, semantic_wide=broad,
                  tuned=nested)
    return models, cuts, stats, scores


def score_binary(models, wide, narrow):
    roles, weak = models
    return dict(weak=estimate(weak, narrow), weak_wide=estimate(weak, wide),
                semantic=estimate(roles, narrow), semantic_wide=estimate(roles, wide))


def save(name, lines):
    with (DEST / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)


def export(index):
    rows = []
    raw = read_chats(DATA / "train.csv", labeled=True, allow_duplicates=True)
    positions = {}
    for i, chat in enumerate(raw):
        if chat.vertical == "Services":
            positions.setdefault(chat.messages, []).append((i, chat.id))
    for chat, spans in source():
        locations = positions[chat.messages]
        offset, key = locations[0]
        for m in spans:
            role = index[chat.messages][m.message, m.start, m.end]
            rows.append(dict(train_row=offset, chat_id=key, copies=len(locations),
                             message=m.message, start=m.start, end=m.end,
                             side="seller" if m.seller else "buyer", text=m.value, code=role, role=ROLES[role]))
    save("annotations.csv", rows)
    return Counter(x["role"] for x in rows)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    index = annotations()
    results = {"roles": export(index)}
    fitted = {}
    metrics, changes, probabilities = [], [], []
    confusion = Counter()
    for split, rows, pools, raw in datasets():
        services = [r for r in rows if r.vertical == "Services"]
        keys = {r.id for r in services}
        base = apply(rows, raw, pools)
        if split != "fit_reader" and base != check_submission(OUTPUT / f"{split}.csv", rows):
            raise ValueError("Regenerate the standard predictions with pipeline.ensemble")
        before = evaluate(rows, base)
        modes = {}
        for prefix, extract in [("", contexts), ("rich_", rich)]:
            wide, narrow, _ = options(services, base, pools, extract=extract)
            if split == "fit_reader":
                models, cuts, stats, scores = train_binary(services, base, wide, narrow, index, extract)
                fitted[prefix] = models, cuts
                results[prefix + "training"] = stats
                modes[prefix + "tuned"] = scores.pop("tuned"), dict.fromkeys(TASKS, 0.)
            else:
                models, cuts = fitted[prefix]
                scores = score_binary(models, wide, narrow)
                modes[prefix + "tuned"] = scores["semantic"], cuts
            for mode, group in scores.items():
                modes[prefix + mode] = group, FIXED
        # The multiclass model uses the same enriched text features and the same candidates.
        if split == "fit_reader":
            items = all_examples(services, index)
            both, focused = {}, {}
            for held in partitions(services):
                learner = train_roles(items, keys - held)
                heads = role_heads(learner)
                both.update(estimate(heads, {k: wide[k] for k in held}))
                focused.update(estimate(heads, {k: narrow[k] for k in held}))
                confusion.update(diagnostic(items, held, learner, split))
            learner = train_roles(items, keys)
            heads = role_heads(learner)
        else:
            if split == "cal":
                confusion.update(diagnostic(all_examples(services, index), keys, learner, split))
            both, focused = estimate(heads, wide), estimate(heads, narrow)
        modes["multiclass"] = focused, FIXED
        modes["multiclass_wide"] = both, FIXED
        for prefix in ("", "rich_"):
            modes[prefix + "agreement"] = agreement(modes[prefix + "weak"][0], focused), FIXED
        results[split] = dict(base=before, combined={})
        previous = predict(base, *modes["weak"])
        previous_scores = evaluate(rows, previous)
        for name, (scores, thresholds) in modes.items():
            for r in services:
                for t, (value, p) in scores[r.id].items():
                    probabilities.append(dict(split=split, mode=name, task=t, chat_id=r.id,
                                              score=p, old=base[r.id], proposed=value, target=r.target))
            for task in (*TASKS, "all"):
                selected = TASKS if task == "all" else (task,)
                pred = predict(base, scores, thresholds, selected)
                change = compare(rows, base, pred, before)
                svc = counts(services, pred)
                metrics.append(dict(split=split, mode=name, task=task, base_f1=before["Services"]["f1"],
                                    f1=svc["f1"], delta_f1=change["Services"], base_macro=before["macro_f1"],
                                    **{k: change[k] for k in ("macro", "delta", "changed", "fixed", "broken", "other")}))
                for r in services:
                    if pred[r.id] != base[r.id]:
                        changes.append(dict(split=split, mode=name, task=task, chat_id=r.id,
                                            old=base[r.id], new=pred[r.id], target=r.target))
                if task == "all":
                    results[split]["combined"][name] = dict(services=svc, macro=change["macro"],
                                                            interval=paired(rows, base, pred),
                                                            vs_weak=compare(rows, previous, pred, previous_scores),
                                                            vs_weak_interval=paired(rows, previous, pred))
                    print(split, name, round(svc["f1"], 5), round(change["macro"], 5),
                          change["fixed"], change["broken"], change["other"], flush=True)
    save("metrics.csv", metrics)
    save("scores.csv", probabilities)
    save("changes.csv", changes)
    save("role_confusion.csv", [dict(split=s, side=t, role=g, predicted=p, count=n)
                                for (s, t, g, p), n in sorted(confusion.items())])
    (DEST / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
