"""Train two independent readers to mine hard candidates on unseen chats."""
import gc
import random
from collections import defaultdict
from time import perf_counter

import torch

from .candidates import partitions, read_options, save_options
from .model import initialize, tokenizer_at
from .reader import batches, forward, marginal_loss, predict
from .run import prepare
from .spans import Format, encode


def halves(rows, seed):
    strata = defaultdict(list)
    for r in rows:
        strata[r.vertical, r.positive].append(r)
    left, right = [], []
    rng = random.Random(seed)
    for key in sorted(strata):
        part = strata[key]
        rng.shuffle(part)
        left.extend(part[::2])
        right.extend(part[1::2])
    if {r.messages for r in left} & {r.messages for r in right}:
        raise ValueError("Repeated dialogues across folds")
    return left, right


def fit_passes(model, schedules, loss_fn, device, lr, label):
    """One optimizer step per dynamic batch. Yield each epoch for held-out scoring."""
    steps = sum(map(len, schedules))
    warmup = max(1, round(steps * 0.08))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01, fused=device.type == "cuda")
    step = 0
    for epoch, groups in enumerate(schedules, 1):
        model.train()
        start = perf_counter()
        total, seen = torch.zeros((), device=device), 0
        for batch in groups:
            step += 1
            optimizer.param_groups[0]["lr"] = lr * min(step / warmup, (steps-step+1) / max(1, steps-warmup))
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            seen += len(batch)
            total += loss.detach() * len(batch)
            if step == 1 or step % 150 == 0:
                print(f"{label} epoch {epoch} step {step}/{steps} loss {total.item()/seen:.4f}", flush=True)
        yield dict(epoch=epoch, loss=total.item()/seen, seconds=round(perf_counter()-start, 1))


def mine_fold(fit, held, tok, device, seed, label):
    torch.manual_seed(seed)
    fmt = Format()
    train, ignored = prepare(fit, tok, fmt)
    print(label, "fit", len(train), "skipped", ignored, "held", len(held), flush=True)
    model = initialize(tok).to(device)
    def loss(model, batch):
        return marginal_loss(forward(model, batch, fmt.width, device), batch)

    schedule = [batches(train, 4096, 32, seed+i) for i in range(2)]
    for progress in fit_passes(model, schedule, loss, device, 1.5e-5, label):
        print(label, progress, flush=True)
    examples = [encode(r, tok, fmt) for r in held]
    return predict(model, examples, fmt.width, device, 4096, 32)


def mine(reader, data, out, device, seed=937):
    train, _ = partitions(reader, data)
    folds = halves(train, seed)
    out.mkdir(exist_ok=True, parents=True)
    tok = tokenizer_at()
    for i, held in enumerate(folds):
        part = out / f"held_{i}.jsonl"
        if part.exists():
            read_options(part, held)
            print("Using", part)
            continue
        options = mine_fold(folds[1-i], held, tok, device, seed+i, f"fold-{i}")
        tmp = part.with_suffix(".tmp")
        save_options(tmp, held, options)
        tmp.replace(part)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
