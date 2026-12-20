"""Constrained span scores and marginal likelihood over all windows of a chat."""
import math
import random

import torch
from torch.nn import functional as F

from .metrics import Candidate
from .spans import value_at


def batches(examples, max_tokens, max_chats, seed=None):
    rng = random.Random(seed)
    ordered = [ex for ex in examples if ex.windows]
    if seed is not None:
        rng.shuffle(ordered)
    ordered.sort(key=lambda e: max(len(w.ids) for w in e.windows) // 16)
    groups, batch = [], []
    windows = longest = 0
    for ex in ordered:
        n = len(ex.windows)
        size = max(len(w.ids) for w in ex.windows)
        if batch and (len(batch) == max_chats or max(size, longest)*(windows+n) > max_tokens):
            groups.append(batch)
            batch, windows, longest = [], 0, 0
        batch.append(ex)
        windows += n
        longest = max(size, longest)
    if batch:
        groups.append(batch)
    if seed is not None:
        rng.shuffle(groups)
    return groups


def band_scores(start, end, starts, ends, width):
    """Output [window, token, length-1]. Zero is the score of NONE."""
    def band(tensor):
        return F.pad(tensor, (0, width-1)).unfold(1, width, 1)
    legal = (starts.unsqueeze(2) != 0) & (starts.unsqueeze(2) == band(ends))
    score = (start - start[:, :1]).unsqueeze(2) + band(end - end[:, :1])
    return score.masked_fill(~legal, -10000.0)


def forward(model, batch, width, device):
    windows = [w for ex in batch for w in ex.windows]
    length = (max(len(w.ids) for w in windows)+7) // 8 * 8

    def padded(name):
        return torch.tensor([getattr(w, name) + [0]*(length-len(w.ids)) for w in windows],
                            dtype=torch.long, device=device)

    ids = padded("ids")
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model(input_ids=ids, attention_mask=ids.ne(0).long())
    return band_scores(output.start_logits.float(), output.end_logits.float(),
                       padded("starts"), padded("ends"), width)


def marginal_loss(scores, batch):
    """Normalize once per chat, including one null option and all valid gold mentions."""
    _, length, width = scores.shape
    window_groups, gold_groups = [], []
    index = 0
    for ex in batch:
        group, gold = [], []
        for w in ex.windows:
            group.append(index)
            gold.extend((index*length+i)*width + (j-i) for i, j in w.gold)
            index += 1
        if ex.chat.positive and not gold:
            raise ValueError(f"No aligned target in {ex.chat.id}")
        window_groups.append(group)
        gold_groups.append(gold)

    def partition(values, groups, include_null):
        # The last two entries are the null score and a sentinel for padding.
        n = values.numel()
        extended = torch.cat((values, values.new_tensor([0., -10000.])))
        k = max(map(len, groups))
        idx = [g + [n+1]*(k-len(g)) + [n if include_null or not g else n+1] for g in groups]
        return torch.logsumexp(extended[torch.tensor(idx, device=scores.device)], dim=1)

    normalizer = partition(torch.logsumexp(scores.flatten(1), dim=1), window_groups, True)
    gold = partition(scores.flatten(), gold_groups, False)
    return (normalizer - gold).mean()


def decode(ex, scores, top=5):
    """Aggregate repeated exact strings while retaining the best source offsets."""
    combined = {}
    best = {}
    for w, matrix in zip(ex.windows, scores):
        width = matrix.shape[-1]
        logits, ids = matrix.flatten().topk(min(32, matrix.numel()))
        for score, idx in zip(logits.tolist(), ids.tolist()):
            if score <= -9999:
                break
            i, delta = divmod(idx, width)
            j = i + delta
            text = value_at(ex.chat, w, i, j)
            if text not in best or score > best[text][0]:
                msg, a, _ = w.positions[i]
                best[text] = (score, msg, a, w.positions[j][2])
            if text in combined:
                other = combined[text]
                combined[text] = max(score, other) + math.log1p(math.exp(-abs(score-other)))
            else:
                combined[text] = score
    return [Candidate(text, combined[text], *best[text][1:])
            for text in sorted(combined, key=combined.get, reverse=True)[:top]]


@torch.inference_mode()
def predict(model, examples, width, device, max_tokens, max_chats, *, top=5):
    if not 1 <= top <= 32:
        raise ValueError("top must be between 1 and 32")
    model.eval()
    options = {ex.chat.id: [] for ex in examples}
    for batch in batches(examples, max_tokens, max_chats):
        scores = forward(model, batch, width, device).cpu()
        for ex, sample in zip(batch, scores.split([len(ex.windows) for ex in batch])):
            options[ex.chat.id] = decode(ex, sample, top=top)
    return options
