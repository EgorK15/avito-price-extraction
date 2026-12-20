"""Candidate features and small chat-level models for combining frozen price predictions."""
from dataclasses import dataclass
import re

import numpy as np
import torch
from torch import nn

from .data import VERTICALS, NONE
from .meaning import NUM, ROLES
from .role_score import decode

OFFER = re.compile(r"забер|возьм|отда(?:дите|шь)|купл|готов|даю|предлаг|соглас|устроит|договорим|сниму|по рукам")
LIMIT = re.compile(r"бюджет|не больше|максим|потолок|рассчитыва|у меня|в наличии|на руках|уложи")
EXTRA = re.compile(r"доплат|залог|комисси|скидк|сброс|скин|доставк|аванс|предоплат|ипотек|обмен|коммунал")
OTHER = re.compile(r"предложили|видел|наш[её]л|брал|покупал|в магазине|на рынке|стоит|цена в объявлении")
RESALE = re.compile(r"скуп|выкуп|готов отдать|продам|продаю|за сколько забер|забер[её]те")
NEGATIVE = re.compile(r"дорого|отказ|не (?:могу|готов|по карману|потяну|осилю)|больше бюджета")
PRICE = re.compile(r"руб|₽|тыс|млн|миллион|лям|(?<=\d)[трkк]\b")
CORE = ("reader", "verifier")
CONTEXT = ("position", "last_buyer", "turn_length", "message_count", "question", "digits",
           "currency", "tail_punctuation", "price_only", "changed_by_rule", "echo_seller",
           "offer", "limit", "incidental", "reported", "selling", "negation",
           "number_of_figures", "same_number", "later_number")
NAMES = (*CORE, "qwen", "reader_gap", "verifier_gap", "rank", "disagree",
         *VERTICALS, *("role_"+name for name in ROLES.values()), *CONTEXT)


def local_features(row, group, display):
    result = []
    last = max((i for i,(side, _) in enumerate(row.messages) if not side), default=-1)
    for j,c in enumerate(group):
        text = row.messages[c.message][1].lower().replace("ё", "е")
        snippet = text[max(0, c.start-42):c.end+42]
        prior = [msg.lower() for side, msg in row.messages[:c.message] if side]
        value = c.text.lower()
        number = NUM.search(value)
        echoed = False
        same = False
        if number:
            echoed = any(number[0] == m[0] for line in prior[-2:] for m in NUM.finditer(line))
            same = any(k != j and other.message == c.message and
                       other.start <= c.start+number.start() and c.start+number.end() <= other.end
                       for k, other in enumerate(group))
        result.append([
            (c.message+1)/len(row.messages), c.message == last, min(len(text)/100, 2.),
            min(len(row.messages)/12, 2.), "?" in text, bool(number), bool(PRICE.search(value)),
            value[-1] in ".!?", text.strip(" ?!.,") == value.strip(" ?!.,"), value != display[j].lower(),
            echoed, *(bool(pattern.search(snippet)) for pattern in (OFFER, LIMIT, EXTRA, OTHER, RESALE, NEGATIVE)),
            min(len(NUM.findall(text)), 4)/4, same,
            any(not seller and bool(NUM.search(msg)) for seller,msg in row.messages[c.message+1:]),
        ])
    return result


def gap(scores, valid):
    """Signed score difference against the strongest other candidate in this chat."""
    values = np.where(valid, scores, -1e6)
    best = values.argmax(axis=1)
    second = np.partition(values, -2, axis=1)[:, -2]
    diff = values-values.max(axis=1, keepdims=True)
    diff[np.arange(len(values)), best] = values.max(axis=1)-second
    return np.where(valid, np.clip(diff, -15., 15.)/10., 0.)


@dataclass
class Panel:
    rows: list
    valid: np.ndarray
    words: np.ndarray
    reader: np.ndarray
    verifier: np.ndarray
    vote: np.ndarray
    fixed: np.ndarray
    extra: np.ndarray

    def features(self, reader=None):
        r = self.reader if reader is None else reader
        if r.shape != self.valid.shape or not np.isfinite(r[self.valid]).all():
            raise ValueError("Invalid reader scores")
        rgap, vgap = gap(r, self.valid), gap(self.verifier, self.valid)
        rank = np.broadcast_to(np.arange(self.valid.shape[1])/4., self.valid.shape)
        parts = (np.clip(r, -25, 25)/10., self.verifier/6., self.vote, rgap, vgap, rank,
                 (rgap >= 0) != (vgap >= 0))
        result = np.concatenate((np.stack(parts, axis=2), self.extra), axis=2).astype(np.float32)
        result[~self.valid] = 0.
        if result.shape[-1] != len(NAMES) or not np.isfinite(result).all():
            raise ValueError("Invalid feature group")
        return result

    def target(self):
        if any(r.target is None for r in self.rows):
            raise ValueError("Unlabeled chat")
        target = np.array([r.target for r in self.rows])
        return (self.words == target[:, None]) & (target[:, None] != NONE) & self.valid

    def base(self, reader=None):
        r = self.reader if reader is None else reader
        return np.where(self.valid, self.fixed + .75*r + .25*self.verifier, -1e6)

    def decode(self, scores, cutoff=0.):
        return decode(self.rows, self.words, np.where(self.valid, scores-cutoff, -1e6))


def list_loss(scores, valid, target):
    """One unit of supervision per chat. Sum mass for identical displayed answers."""
    logits = scores.masked_fill(~valid, -1e6)
    null = torch.zeros_like(logits[:, :1])
    y = target & valid
    numerator = torch.cat((logits.masked_fill(~y, -1e6),
                           null.masked_fill(y.any(dim=1, keepdim=True), -1e6)), dim=1)
    return (torch.logsumexp(torch.cat((logits, null), dim=1), dim=1) -
            torch.logsumexp(numerator, dim=1)).mean()


class Combiner(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.n = len(CORE) if mode == "scores" else len(NAMES)
        self.network = nn.Sequential(nn.Linear(self.n, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, x, base):
        offset = self.network(x[..., :self.n]).squeeze(-1)
        return offset + base if self.mode == "residual" else offset


def fit_net(mode, x, valid, target, base, seed):
    torch.manual_seed(seed)
    net = Combiner(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=.025, weight_decay=.04)
    x, valid, y, base = [torch.as_tensor(a) for a in (x, valid, target, base.astype(np.float32))]
    for _ in range(90):
        opt.zero_grad(set_to_none=True)
        scores = net(x, base)
        loss = list_loss(scores, valid, y)
        if mode == "residual":
            loss = loss + .02*(scores[valid]-base[valid]).square().mean()
        loss.backward()
        opt.step()
    return net.eval()


def fit_trees(x, valid, target, seed):
    from lightgbm import LGBMClassifier
    clf = LGBMClassifier(n_estimators=110, num_leaves=7, min_child_samples=25, learning_rate=.055,
                         reg_lambda=2., colsample_bytree=.85, random_state=seed, n_jobs=3,
                         deterministic=True, force_col_wise=True, verbosity=-1)
    # A duplicated positive literal should not receive extra weight.
    weight = np.where(target, 1./np.maximum(1, target.sum(1, keepdims=True)), 1.)
    clf.fit(x[valid], target[valid].astype(int), sample_weight=weight[valid], feature_name=list(NAMES))
    return clf.booster_


@torch.inference_mode()
def infer(model, x, base):
    if isinstance(model, Combiner):
        return model(torch.from_numpy(x), torch.as_tensor(base, dtype=torch.float32)).numpy()
    return model.predict(x.reshape(-1, x.shape[-1]), raw_score=True, num_threads=3).reshape(base.shape)
