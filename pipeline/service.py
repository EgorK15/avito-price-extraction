"""Train the auxiliary role head, then score candidates with the binary head."""
from collections import Counter
import csv
import json

import numpy as np
import torch

from price.candidates import partitions, read_options
from price.crossfit import fit_passes, halves
from price.model import initialize
from price.multitask import CLASSES, MultiVerifier, WEIGHTS, targets
from price.run import dump, file_hash
from price.spans import Format
from price.verifier import SEED, encode_options, pack, sample
from .roles import TRAIN, load_mentions, labels, stored_labels
from .paths import BASE, DATA, VERIFY, MEANING

MANUAL = MEANING / "overrides.csv"
EPOCHS = 3
LR = 1.5e-5
K = 5


def reviewed():
    if not MANUAL.exists():
        return {}
    with MANUAL.open(encoding="utf-8-sig", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    data = {x["key"]: x["role"] for x in pairs}
    if len(data) != len(pairs) or not set(data.values()) <= set(CLASSES):
        raise ValueError("Invalid training role overrides")
    return data


def role_labels():
    rows = load_mentions(TRAIN)
    roles = dict(zip([m.key for m in rows], labels("focus_train", rows), strict=True))
    _, manual = stored_labels(rows)
    manual.update(reviewed())
    print("Reviewed training roles", len(manual), flush=True)
    if not manual.keys() <= roles.keys():
        raise ValueError("Reviewed role is not a training mention")
    roles.update(manual)
    return roles


def training_data(tok):
    rows, _ = partitions(BASE, DATA)
    options = {}
    for i, fold in enumerate(halves(rows, 937)):
        options.update(read_options(VERIFY / f"held_{i}.jsonl", fold))
    marked = encode_options(rows, options, tok, Format())
    roles = role_labels()
    if not {key.split(":")[0] for key in roles} <= set(options):
        raise ValueError("Role data outside fit split")
    gold = {(r.id, j): targets(r, c, roles) for r in rows for j,c in enumerate(options[r.id])}
    batches = [pack(sample(rows, options, marked, SEED+i), SEED+i) for i in range(EPOCHS)]
    stats = []
    for epoch in batches:
        examples = [(x.cid, x.rank) for batch in epoch for x in batch]
        stats.append(dict(n=len(examples), role_chats=len({k for k,j in examples if gold[k,j][1] >= 0}),
                          **{name: Counter(gold[key][idx] for key in examples)
                             for idx,name in enumerate(("exact","role","boundary"))}))
    control = json.loads((VERIFY/"model/fit.json").read_text())
    if control["counts"] != [s["n"] for s in stats] or control["seed"] != SEED:
        raise ValueError("Original verifier schedule has changed")
    print("Supervision", stats, flush=True)
    return batches, gold, stats


def forward(model, batch, device):
    n = (max(len(x.ids) for x in batch)+7)//8 * 8
    tokens = torch.tensor([x.ids+[0]*(n-len(x.ids)) for x in batch], device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model(input_ids=tokens, attention_mask=tokens.ne(0).long())
    output.logits = output.logits.float()
    output.role = output.role.float()
    output.boundary = output.boundary.float()
    return output


def train(kind, path, tok, device, batches, gold, stats):
    from price.multitask import objective
    if (path / "config.json").exists():
        raise FileExistsError(path)
    torch.manual_seed(SEED)
    model = MultiVerifier(initialize(tok, verifier=True), tok).to(device)
    weights = WEIGHTS[kind]

    def loss(model, batch):
        y = torch.tensor([gold[x.cid,x.rank] for x in batch], device=device)
        return objective(forward(model,batch,device), y, weights)

    history = []
    for progress in fit_passes(model, batches, loss, device, LR, kind):
        history.append(progress)
        print(kind, progress, flush=True)
    model.save(path, tok)
    sources = [TRAIN, MEANING/"focus_train.jsonl", MANUAL, VERIFY/"held_0.jsonl", VERIFY/"held_1.jsonl",
               BASE/"training.json", VERIFY/"model/fit.json"]
    dump(path/"fit.json", dict(kind=kind, weights=weights, seed=SEED, lr=LR, classes=CLASSES,
                               history=history, counts=stats, hashes={str(p):file_hash(p) for p in sources if p.exists()}))


@torch.inference_mode()
def score(model, rows, batches, device):
    positions = {r.id: i for i, r in enumerate(rows)}
    valid = np.zeros((len(rows), K), dtype=bool)
    result = {k: np.zeros((*valid.shape, n), dtype=np.float32)
              for k, n in (("logits", 2), ("role", len(CLASSES)), ("boundary", 2))}
    for batch in batches:
        output = forward(model, batch, device)
        coords = ([positions[x.cid] for x in batch], [x.rank for x in batch])
        valid[coords] = True
        for key in result:
            result[key][coords] = getattr(output, key).cpu().numpy()
    if not all(np.isfinite(arr).all() for arr in result.values()):
        raise ValueError("Nonfinite outputs")
    return dict(valid=valid, **result)
