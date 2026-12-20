"""Independent ablations on labeled data. No command here accepts a hidden split."""
import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from price.candidates import partitions, read_options
from price.crossfit import halves
from price.data import VERTICALS, NONE, check_submission
from price.metrics import decide, evaluate
from price.rule_trials import DESCRIPTIONS, propose
from price.service_context import proposal
from .paths import BASE, DATA, VERIFY, OUTPUT, dataset, original
from .postprocess import apply, correction

DEST = Path("runs/rule_audit")
EXTRA = {
    "list_index": "Номер пункта в нумерованном списке",
    "price_reply": "Краткий ответ на вопрос о выкупе с реакцией продавца",
    "expected_budget": "Предполагаемая сумма в ответе об ожиданиях",
    "asking_price": "Явная запрашиваемая цена выкупа",
    "loan_principal": "Исключить размер запрашиваемого кредита",
}
RULES = {**DESCRIPTIONS, **EXTRA}
CANDIDATE = ("later", "compound_dot")
# Prespecified subsets for comparing narrow and broad approaches.
GROUPS = {
    "service_candidates": ("list_index", "price_reply", "expected_budget"),
    "bounds": ("thousand_dot", "simple_dot", "words_currency", "clipped", "split_word"),
    "bids": ("later", "earlier", "resale"),
    "partial": ("installment", "exchange", "shortfall", "discount"),
    "previous": ("previous_services", "previous_realty_A", "previous_realty_B"),
    "candidate": CANDIDATE,
}


def datasets():
    fit, cal = partitions(BASE, DATA)
    pools = {}
    for i, fold in enumerate(halves(fit, 937)):
        pools.update(read_options(VERIFY/f"held_{i}.jsonl", fold))
    cuts = json.loads((BASE/"reader.json").read_text(encoding="utf-8"))["thresholds"]
    yield "fit_reader", fit, pools, decide(fit, pools, cuts)
    for split in ("cal", "val"):
        rows = cal if split == "cal" else dataset("val")
        answers = check_submission(OUTPUT/f"{split}_base.csv", rows)
        yield split, rows, original(split,rows), answers


def trial(row, old, pool):
    chat = replace(row, id="", target=None)
    variants = propose(chat, old, pool)
    change = proposal(chat, old, pool)
    if change and change.reason in EXTRA:
        variants[change.reason] = change.price
    for name, value in variants.items():
        if value == old or not value or (value != NONE and not any(
                not s and value in m for s,m in chat.messages)):
            raise ValueError(f"Bad proposal for {name}")
    return variants


def context_probe(row, pool):
    """Measure template coverage independently of the actual decision, without scoring it as a gain."""
    if row.vertical not in ("Realty", "Services"):
        return set()
    events = set()
    chat = replace(row, id="", target=None)
    for simulated in {NONE, row.target, *(c.text for c in pool)}:
        edit = correction(chat, simulated, pool)
        if edit is not None:
            outcome = "correct" if edit.price == row.target else "lost" if simulated == row.target else "other"
            events.add((edit.reason, outcome))
    return events


def merge(variants, keys):
    """Apply at most one update per chat. Conflicting checks abstain."""
    result = {}
    for cid, edits in variants.items():
        answers = {edits[k] for k in keys if k in edits}
        if len(answers) == 1:
            result[cid] = answers.pop()
    return result


def compare(rows, old, new, baseline):
    result = evaluate(rows, new)
    changes = [r for r in rows if old[r.id]!=new[r.id]]
    fix = sum(new[r.id]==r.target for r in changes)
    loss = sum(old[r.id]==r.target for r in changes)
    return dict(changed=len(changes), fixed=fix, broken=loss, other=len(changes)-fix-loss,
                macro=result["macro_f1"], delta=result["macro_f1"]-baseline["macro_f1"],
                **{v:result[v]["f1"]-baseline[v]["f1"] for v in VERTICALS})


def paired(rows, old, new, seed=1729):
    """Paired, vertical-stratified bootstrap using sufficient count patterns."""
    rng = np.random.default_rng(seed)
    scores = np.zeros(10000)
    for v in VERTICALS:
        table = Counter((int(r.positive), int(old[r.id]!=NONE), int(old[r.id]==r.target and r.positive),
                         int(new[r.id]!=NONE), int(new[r.id]==r.target and r.positive))
                        for r in rows if r.vertical==v)
        counts = np.asarray(list(table.values()))
        draws = rng.multinomial(counts.sum(), counts/counts.sum(), size=len(scores))
        t, p0, c0, p1, c1 = (draws @ np.array(list(table))).T
        scores += .5*(c1/np.maximum(1,t+p1)-c0/np.maximum(1,t+p0))
    return np.quantile(scores,[.025,.975]).tolist()


def save(file, records):
    with (DEST/file).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    from .realty import LEVEL

    DEST.mkdir(exist_ok=True, parents=True)
    stats, errors, changes, probes, reports = [], [], [], [], {}
    profiles = {}
    selection = None
    for split, rows, pool, raw in datasets():
        base = apply(rows, raw, pool)
        if split != "fit_reader" and base != check_submission(OUTPUT/f"{split}.csv", rows):
            raise ValueError("Incompatible solution. Rerun pipeline.ensemble first.")
        before = evaluate(rows, base)
        variants = {}
        coverage = Counter()
        for r in rows:
            key = r.id
            old = base[key]
            if old != r.target:
                kind = "extra" if not r.positive else "missed" if old==NONE else "wrong"
                rank = next((i+1 for i,c in enumerate(pool[key]) if c.text==r.target), "")
                errors.append(dict(split=split, chat_id=key, vertical=r.vertical, kind=kind,
                                   prediction=old, target=r.target, target_rank=rank))
            edits = trial(r, old, pool[key])
            coverage.update(context_probe(r, pool[key]))
            if old != raw[key]:
                edit = correction(r, raw[key], pool[key])
                group = "previous_services" if r.vertical == "Services" else "previous_realty_"+LEVEL[edit.reason]
                edits[group] = old
            if edits:
                variants[key] = edits
                for name,pred in edits.items():
                    initial = raw[key] if name in GROUPS["previous"] else old
                    changes.append(dict(split=split, chat_id=key, vertical=r.vertical, rule=name, old=initial,
                                        new=pred, target=r.target, status="fixed" if pred==r.target else
                                        "broken" if initial==r.target else "other"))
        for (reason, outcome), n in sorted(coverage.items()):
            probes.append(dict(split=split, rule=reason, outcome=outcome, chats=n))
        metrics = {}
        profiles[split] = metrics
        for rule in list(RULES)+list(GROUPS["previous"]):
            source = raw if rule in GROUPS["previous"] else base
            pred = source | merge(variants, (rule,))
            metrics[rule] = compare(rows, source, pred, before if source is base else evaluate(rows,raw))
            stats.append(dict(split=split, rule=rule, **metrics[rule]))
        if split == "cal":
            # Use only the development predictions to choose transferable checks.
            selected = []
            for name in RULES:
                train, check = profiles["fit_reader"][name], metrics[name]
                if (train["fixed"] >= max(3, 2*train["broken"]) and train["delta"] > 0
                        and check["fixed"] > check["broken"] and check["delta"] > 0):
                    selected.append(name)
            selection = tuple(selected)
        reports[split] = {"baseline": before, "groups": {}}
        groups = GROUPS if selection is None else dict(GROUPS, train_selection=selection)
        for name, keys in groups.items():
            source = raw if name=="previous" else base
            pred = source | merge(variants, keys)
            summary = compare(rows, source, pred, before if source is base else evaluate(rows,raw))
            stats.append(dict(split=split, rule=name, **summary))
            reports[split]["groups"][name] = dict(rules=keys, scores=evaluate(rows,pred),
                                                   interval=paired(rows,source,pred))
        print(split, before["macro_f1"], len(variants), flush=True)
    for item in stats:
        item["description"] = RULES.get(item["rule"], "")
    save("rules.csv", stats)
    if probes:
        save("coverage_probe.csv", probes)
    save("errors.csv", errors)
    save("changes.csv", changes)
    (DEST/"rules.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False),encoding="utf-8")
    print("Selected from training folds", selection)


if __name__ == "__main__":
    main()
