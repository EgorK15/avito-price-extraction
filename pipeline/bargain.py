"""Continue the reader on mixed batches with only bargaining pairs enabled."""
from collections import Counter
import random

import numpy as np
import torch

from price.candidates import partitions, save_options
from price.crossfit import fit_passes
from price.model import restore
from price.reader import batches, decode, forward, marginal_loss
from price.run import dump, prepare
from price.spans import Format
from .augmentation_data import TOPICS, cases
from .bargaining import bargaining
from .paths import BASE, DATA, READER

SEEDS = (118, 419, 805)
ARMS = ("bargain",)
STEPS, REAL, LR = 96, 12, 4e-6
FMT = Format()


def extra(arm):
    if arm == "all":
        return cases()
    if arm != "mixed":
        return [c for c in cases() if c.topic == arm]
    rng = random.Random(SEEDS[0])
    pairs = list(zip(cases()[::2], cases()[1::2]))
    return [c for topic in TOPICS for pair in rng.sample([p for p in pairs if p[0].topic == topic], 32)
            for c in pair]


def sources():
    return dict(negation=[x.chat for x in cases() if x.topic == "negation"],
                mixed=[x.chat for x in extra("mixed")],
                bargain=bargaining())


def schedule(real, pairs, seed):
    rng = random.Random(seed)
    picked = rng.sample(real, STEPS*REAL)
    picked.sort(key=lambda x: max(len(w.ids) for w in x.windows))
    result = [picked[i:i+REAL] for i in range(0, len(picked), REAL)]
    rng.shuffle(result)
    for group in pairs.values():
        for batch, pair in zip(result, rng.sample(group, len(group)), strict=True):
            batch.extend(pair)
    return result


def active(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    groups = ("negation", "mixed", "bargain")
    return [True]*REAL + [arm == g or (arm == "both" and g != "negation") for g in groups for _ in range(2)]


def microbatches(batch, mask, budget=3072):
    """Keep all windows of a chat together. Split very long batches before backprop."""
    items, used, longest = [], 0, 0
    for ex, use in zip(batch, mask, strict=True):
        length = max(len(w.ids) for w in ex.windows)
        if items and max(longest, length)*(used+len(ex.windows)) > budget:
            yield items
            items, used, longest = [], 0, 0
        items.append((ex, use))
        used += len(ex.windows)
        longest = max(longest, length)
    if items:
        yield items


def tune(model, device, groups, arm, seed):
    torch.manual_seed(seed)
    mask = active(arm)

    def loss(model, batch):
        # Accumulate gradients within a single optimizer step. Splits do not depend on the arm.
        chunks = list(microbatches(batch, mask))
        total = 0.
        for i, chunk in enumerate(chunks):
            scores = forward(model, [ex for ex,_ in chunk], FMT.width, device)
            indices, enabled = [], []
            offset = 0
            for ex, use in chunk:
                if use:
                    enabled.append(ex)
                    indices.extend(range(offset, offset+len(ex.windows)))
                offset += len(ex.windows)
            if enabled:
                piece = marginal_loss(scores.index_select(0, torch.tensor(indices, device=device)), enabled)
                piece = piece * (len(enabled)/sum(mask))
            else:
                piece = scores.sum()*0.
            if i+1 < len(chunks):
                piece.backward()
                piece = piece.detach()
            total = total + piece
        return total

    history, = fit_passes(model, [groups], loss, device, LR, f"{arm}/{seed}")
    return history


def at_original_offset(example, matrices, candidate):
    """If the text falls out of the decoder shortlist, score its original literal occurrence."""
    for w, matrix in zip(example.windows, matrices):
        for pos, (msg, start, _) in enumerate(w.positions):
            if msg != candidate.message or start != candidate.start or not w.starts[pos]:
                continue
            for j in range(pos, min(pos+FMT.width, len(w.ids))):
                if w.ends[j] == msg+1 and w.positions[j][2] == candidate.end:
                    return float(matrix[pos, j-pos])
    raise ValueError(f"Unaligned original candidate in {example.chat.id}")


@torch.inference_mode()
def infer(model, device, dest, split, rows, examples, pool):
    model.eval()
    positions = {r.id: i for i,r in enumerate(rows)}
    frozen = np.zeros((len(rows), 5), np.float32)
    result = {r.id: [] for r in rows}
    counts = Counter()
    for batch in batches(examples, 4096, 32):
        scores = forward(model, batch, FMT.width, device).cpu()
        for ex, matrix in zip(batch, scores.split([len(x.windows) for x in batch])):
            cid = ex.chat.id
            fresh = decode(ex, matrix, top=32)
            result[cid] = fresh[:5]
            if pool is None:
                continue
            lookup = {c.text: c.score for c in fresh}
            for j, c in enumerate(pool[cid]):
                if c.text in lookup:
                    value = lookup[c.text]
                else:
                    value = at_original_offset(ex, matrix, c)
                    counts["fallback"] += 1
                counts["total"] += 1
                frozen[positions[cid], j] = value
    if not np.isfinite(frozen).all():
        raise ValueError("Non-finite score")
    save_options(dest / f"{split}.jsonl", rows, result)
    if pool is not None:
        np.savez_compressed(dest / f"{split}.npz", ids=[r.id for r in rows], scores=frozen)
    print(dest.name, split, dict(counts), flush=True)
    return counts


def train(device):
    if (READER / "config.json").exists():
        raise FileExistsError(READER)
    model, tok = restore(BASE)
    ready, _ = prepare(partitions(BASE, DATA)[0], tok, FMT)
    pairs = {}
    for kind, rows in sources().items():
        encoded, ignored = prepare(rows, tok, FMT)
        if ignored or len(encoded) != 2 * STEPS:
            raise ValueError(f"Bad synthetic pairs for {kind}")
        pairs[kind] = list(zip(encoded[::2], encoded[1::2], strict=True))
    groups = schedule(ready, pairs, 805)
    history = tune(model.to(device), device, groups, "bargain", 805)
    model.save_pretrained(READER, safe_serialization=True)
    tok.save(str(READER / "bpe.json"))
    dump(READER / "run.json", dict(seed=805, arm="bargain", history=history))
