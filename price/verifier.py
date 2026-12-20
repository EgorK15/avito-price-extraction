"""A cross-encoder estimates whether a marked price is the exact final answer."""
import json
import random
import re
from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from .candidates import partitions, read_options, save_options
from .crossfit import fit_passes, halves
from .model import initialize, tokenizer_at
from .run import dump
from .spans import MARKERS, Format, encode

LENGTH = 256
SEED = 127


@dataclass
class Marked:
    cid: str
    rank: int
    ids: list[int]


def mark(w, c, base, length):
    """Translate a candidate back to token boundaries, preserving its exact occurrence."""
    group = c.message + 1
    i = next((k for k, g in enumerate(w.starts) if g == group and w.positions[k][1] == c.start), None)
    if i is None:
        return None
    j = next((k for k in range(i, len(w.ids)) if w.ends[k] == group and w.positions[k][2] == c.end), None)
    if j is None:
        return None
    open_id = base + len(MARKERS)
    # Reserve BOS, vertical, two delimiters, and space to restore a role and SEP.
    space = length - 6
    if j - i + 1 > space:
        raise ValueError("Candidate too long")
    left = max(2, min(len(w.ids)-space, i-(space-(j-i+1))//2))
    stop = min(len(w.ids), left+space)
    ids = w.ids[:2]
    if left > 2 and w.positions[left][0] >= 0:
        role = next(t for t in reversed(w.ids[:left]) if t in (base, base+1))
        ids.append(role)
    ids.extend(w.ids[left:i] + [open_id] + w.ids[i:j+1] + [open_id+1] + w.ids[j+1:stop])
    if ids[-1] != 2:
        ids.append(2)
    if len(ids) > length or not left <= i <= j < stop:
        raise ValueError("Lost candidate when cropping")
    return ids


def encode_options(rows, options, tok, fmt, length=LENGTH):
    """Features are independent of labels, reader scores and candidate rank."""
    result = {}
    base = tok.get_vocab_size(with_added_tokens=False)
    for r in rows:
        ex = encode(r, tok, fmt)
        group = []
        for rank, c in enumerate(options[r.id]):
            for w in ex.windows:
                ids = mark(w, c, base, length)
                if ids is not None:
                    group.append(Marked(r.id, rank, ids))
                    break
            else:
                raise ValueError(f"Unaligned candidate in {r.id} at rank {rank}")
        result[r.id] = group
    return result


def sample(rows, options, features, seed):
    """Take matching positives and a changing hard negative from each OOF list."""
    rng = random.Random(seed)
    picked = []
    for r in rows:
        negatives = []
        for item, c in zip(features[r.id], options[r.id]):
            if r.positive and c.text == r.target:
                picked.append(item)
            else:
                negatives.append((item, c))
        if not negatives:
            continue
        # Keep the strongest false price, sometimes expose another plausible competitor.
        index = 0
        if r.positive and len(negatives) > 1 and rng.random() < 0.35:
            plausible = [k for k, (_, c) in enumerate(negatives[1:], 1) if re.search(r"\d", c.text)]
            if plausible:
                index = rng.choice(plausible)
        item, c = negatives[index]
        # Subsample uninformative negatives such as punctuation in an empty negotiation.
        if r.positive or c.score >= -7 or re.search(r"\d", c.text) or rng.random() < 0.25:
            picked.append(item)
    return picked


def pack(items, seed=None):
    rng = random.Random(seed)
    items = list(items)
    if seed is not None:
        rng.shuffle(items)
    items.sort(key=lambda x: len(x.ids)//16)
    batches, current = [], []
    longest = 0
    for item in items:
        if len(current) == 32 or (len(current)+1)*max(longest, len(item.ids)) > 4096:
            batches.append(current)
            current, longest = [], 0
        current.append(item)
        longest = max(longest, len(item.ids))
    if current:
        batches.append(current)
    if seed is not None:
        rng.shuffle(batches)
    return batches


def logits(model, batch, device):
    n = (max(len(x.ids) for x in batch)+7)//8 * 8
    tokens = torch.tensor([x.ids+[0]*(n-len(x.ids)) for x in batch], device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model(input_ids=tokens, attention_mask=tokens.ne(0).long())
    return output.logits.float()


@torch.inference_mode()
def verify(model, rows, options, tok, fmt, device):
    model.eval()
    features = encode_options(rows, options, tok, fmt)
    result = {k: list(group) for k, group in options.items()}
    for batch in pack(x for group in features.values() for x in group):
        scores = logits(model, batch, device)
        for x, score in zip(batch, (scores[:, 1]-scores[:, 0]).tolist()):
            c = options[x.cid][x.rank]
            result[x.cid][x.rank] = replace(c, score=score)
    return result


def train_verifier(reader, data, out, device, epochs=3):
    training, _ = partitions(reader, data)
    options = {}
    for i, fold in enumerate(halves(training, 937)):
        options.update(read_options(out / f"held_{i}.jsonl", fold))
    checkpoint = out / "model"
    if (checkpoint / "config.json").exists():
        raise FileExistsError(checkpoint)
    torch.manual_seed(SEED)
    tok = tokenizer_at()
    features = encode_options(training, options, tok, Format())
    target = {r.id: r.target for r in training}
    schedule = [pack(sample(training, options, features, SEED+i), SEED+i) for i in range(epochs)]
    print("Verifier training, candidates per epoch:", [sum(map(len, e)) for e in schedule], flush=True)

    def loss(model, batch):
        y = torch.tensor([int(options[x.cid][x.rank].text == target[x.cid]) for x in batch], device=device)
        return F.cross_entropy(logits(model, batch, device), y)

    model = initialize(tok, verifier=True).to(device)
    history = []
    for progress in fit_passes(model, schedule, loss, device, 1.5e-5, "verifier"):
        history.append(progress)
        print(progress, flush=True)
    model.save_pretrained(checkpoint, safe_serialization=True)
    tok.save(str(checkpoint / "bpe.json"))
    dump(checkpoint / "fit.json", dict(seed=SEED, length=LENGTH, epochs=history, chats=len(training),
                                      counts=[sum(map(len, e)) for e in schedule]))


def score_split(reader, data, out, device, split):
    from tokenizers import Tokenizer
    from transformers import AutoModelForSequenceClassification
    from .data import read_chats

    checkpoint = out / "model"
    fmt = Format(**json.loads((reader / "reader.json").read_text(encoding="utf-8"))["format"])
    if split == "cal":
        _, rows = partitions(reader, data)
        path = out / "cal_candidates.jsonl"
    else:
        rows = read_chats(data / f"{split}.csv", labeled=split == "val")
        path = reader / f"{split}_candidates.jsonl"
    options = read_options(path, rows)
    tok = Tokenizer.from_file(str(checkpoint / "bpe.json"))
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True).to(device)
    results = verify(model, rows, options, tok, fmt, device)
    save_options(out / f"{split}_verified.jsonl", rows, results)
    print(split, "verified", sum(map(len, results.values())), flush=True)
