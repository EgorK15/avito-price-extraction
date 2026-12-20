"""Rank all Services candidates against a single abstention option per chat."""
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from price.crossfit import fit_passes
from price.data import NONE
from price.run import dump
from price.spans import Format
from price.verifier import encode_options, logits, pack
from .ensemble import K
from .evaluate_rules import datasets
from .paths import MULTI

DEST = Path("runs/listwise_service")
SEED = 127


def batches(groups, seed):
    """Keep the competing candidates together and limit padded token count."""
    rng = random.Random(seed)
    ordered = [g for g in groups.values() if g]
    rng.shuffle(ordered)
    ordered.sort(key=lambda g: max(len(x.ids) for x in g)//16)
    result, batch, width, size = [], [], 0, 0
    for group in ordered:
        n = max(len(x.ids) for x in group)
        if size and ((size+len(group))*max(width, n) > 4096 or size+len(group) > 32):
            result.append(batch)
            batch, width, size = [], 0, 0
        batch.append(group)
        width, size = max(width, n), size+len(group)
    if batch:
        result.append(batch)
    rng.shuffle(result)
    return result


def objective(values, coords, y):
    """Column K is NONE. Empty candidate slots cannot enter the softmax."""
    scores = values.new_full((len(y), K+1), -1e4)
    scores[:, K] = 0.
    scores[coords] = values
    return F.cross_entropy(scores, y)


def supervise(rows, pools, groups):
    target = {}
    for r in rows:
        if r.target is None:
            raise ValueError("Unlabeled chat")
        if r.target == NONE:
            target[r.id] = K
            continue
        rank = next((j for j, c in enumerate(pools[r.id]) if c.text == r.target), None)
        if rank is not None:
            target[r.id] = rank
    # A missing gold span is an extraction failure, not a true negative.
    return {k: group for k, group in groups.items() if k in target and group}, target


@torch.inference_mode()
def score(model, rows, groups, device):
    model.eval()
    out = np.zeros((len(rows), K), np.float32)
    index = {r.id: i for i, r in enumerate(rows)}
    for batch in pack(item for group in groups.values() for item in group):
        z = logits(model, batch, device)
        out[[index[x.cid] for x in batch], [x.rank for x in batch]] = (z[:, 1]-z[:, 0]).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite verifier")
    return out


def main():
    from tokenizers import Tokenizer
    from transformers import AutoModelForSequenceClassification

    device = torch.device("cuda")
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    DEST.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(MULTI / "bpe.json"))
    prepared = {}
    for split, rows, pools, _ in datasets():
        section = [r for r in rows if r.vertical == "Services"]
        groups = encode_options(section, pools, tok, Format())
        if split == "fit_reader":
            train, target = supervise(section, pools, groups)
            print("Train groups", len(train), "candidates", sum(map(len, train.values())), flush=True)
        else:
            prepared[split] = section, groups
    model = AutoModelForSequenceClassification.from_pretrained(
        MULTI, local_files_only=True, use_safetensors=True).to(device)

    def loss(model, batch):
        items = [x for group in batch for x in group]
        z = logits(model, items, device)
        coords = ([i for i, group in enumerate(batch) for _ in group], [x.rank for x in items])
        y = torch.tensor([target[group[0].cid] for group in batch], device=device)
        return objective(z[:, 1]-z[:, 0], coords, y)

    history = []
    schedule = [batches(train, SEED+i) for i in range(2)]
    for progress in fit_passes(model, schedule, loss, device, 5e-6, "listwise"):
        print(progress, flush=True)
        history.append(progress)
        for split, (rows, groups) in prepared.items():
            values = score(model, rows, groups, device)
            np.savez_compressed(DEST / f"{split}_{progress['epoch']}.npz",
                                ids=[r.id for r in rows], scores=values)
        dump(DEST / "history.json", history)
        print("Scored", progress["epoch"], flush=True)


if __name__ == "__main__":
    main()
