"""Train the existing exact-answer head jointly with masked role and boundary labels."""
import re
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from .meaning import ROLES, mention
from .spans import MARKERS

IGNORE = -100
CLASSES = tuple(ROLES)
WEIGHTS = {"role": (.20, 0.), "boundary": (0., .20), "joint": (.20, .20)}


def boundary_target(row, candidate):
    """Only compare two boundaries of the same price occurrence in a buyer turn."""
    if row.target is None:
        raise ValueError("A labeled chat is required")
    side, text = row.messages[candidate.message]
    if side or text[candidate.start:candidate.end] != candidate.text:
        raise ValueError("Candidate is not a literal buyer span")
    if not row.positive:
        return IGNORE
    if candidate.text == row.target:
        return 1
    # Avoid learning that another amount (or an unrelated number) has bad boundaries.
    digits = tuple(i for i in range(candidate.start, candidate.end) if text[i].isdigit())
    if not digits:
        return IGNORE
    for hit in re.finditer(re.escape(row.target), text):
        a,b = hit.span()
        if (a and text[a-1].isdigit() and text[a].isdigit()) or (
                b < len(text) and text[b-1].isdigit() and text[b].isdigit()):
            continue
        if digits == tuple(i for i in range(a,b) if text[i].isdigit()):
            return 0
    return IGNORE


def targets(row, candidate, labels):
    m = mention(row, candidate)
    role = labels.get(m.key) if m else None
    return (int(row.positive and row.target == candidate.text),
            CLASSES.index(role) if role is not None else IGNORE,
            boundary_target(row, candidate))


def masked_loss(logits, y):
    valid = (y != IGNORE)
    return F.cross_entropy(logits, y, ignore_index=IGNORE, reduction="sum") / valid.sum().clamp_min(1)


def objective(output, y, weights):
    loss = F.cross_entropy(output.logits, y[:, 0])
    if weights[0]:
        loss = loss + weights[0]*masked_loss(output.role, y[:, 1])
    if weights[1]:
        loss = loss + weights[1]*masked_loss(output.boundary, y[:, 2])
    return loss


class MultiVerifier(nn.Module):
    """The two auxiliary heads add no dropout or changes to the binary classifier."""

    def __init__(self, base, tok):
        super().__init__()
        self.base = base
        self.open_id = tok.get_vocab_size(with_added_tokens=False) + len(MARKERS)
        dim = base.config.hidden_size
        # Resolve all head parameters identically without changing the backbone RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.aux = nn.ModuleDict({"role": nn.Linear(dim, len(CLASSES)),
                                      "boundary": nn.Linear(2*dim, 2)})
            self.aux.apply(base._init_weights)

    def forward(self, input_ids, attention_mask):
        hidden = self.base.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        exact = self.base.classifier(hidden)
        batch = torch.arange(len(input_ids), device=input_ids.device)
        left = (input_ids == self.open_id).long().argmax(dim=1)
        right = (input_ids == self.open_id+1).long().argmax(dim=1)
        edge = torch.cat((hidden[batch,left], hidden[batch,right]), dim=-1)
        return SimpleNamespace(logits=exact, role=self.aux["role"](hidden[:,0]),
                               boundary=self.aux["boundary"](edge))

    def save(self, path, tok):
        self.base.save_pretrained(path, safe_serialization=True)
        save_file(self.aux.state_dict(), str(path / "aux.safetensors"))
        tok.save(str(path / "bpe.json"))

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer
        from transformers import AutoModelForSequenceClassification

        tok = Tokenizer.from_file(str(path / "bpe.json"))
        base = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True)
        model = cls(base, tok)
        model.aux.load_state_dict(load_file(str(path / "aux.safetensors")))
        return model.eval(), tok
