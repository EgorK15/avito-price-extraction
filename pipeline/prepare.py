"""Materialize candidate evidence before ranking. Keep GPU models sequential."""
import argparse
import gc

import numpy as np
import torch

from price.candidates import extract
from price.local_check import collect
from price.meaning import index_mentions
from price.model import restore
from price.multitask import CLASSES, MultiVerifier
from price.spans import Format, encode
from price.verifier import Marked, encode_options, logits, pack, score_split
from . import bargain, roles, service
from .paths import (BASE, DATA, VERIFY, MULTI, READER, ROLES, candidates, dataset, original)


@torch.inference_mode()
def classify(rows, pool, split, device):
    from tokenizers import Tokenizer
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        ROLES, local_files_only=True, use_safetensors=True).to(device).eval()
    tok = Tokenizer.from_file(str(ROLES / "bpe.json"))
    mentions, _ = index_mentions(rows, pool)
    batch_items = [Marked(m.key, i, roles.encode_role(m, tok)) for i,m in enumerate(mentions.values())]
    prob = np.zeros((len(mentions), len(CLASSES)), dtype=np.float32)
    for batch in pack(batch_items):
        prob[[x.rank for x in batch]] = torch.softmax(logits(model, batch, device), 1).cpu().numpy()
    if not np.allclose(prob.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid role probabilities")
    np.savez_compressed(ROLES/f"{split}.npz", keys=list(mentions), prob=prob, classes=CLASSES)


def score_service(rows, pool, split, device):
    model, tok = MultiVerifier.load(MULTI)
    marked = encode_options(rows, pool, tok, Format())
    batches = pack(x for group in marked.values() for x in group)
    scores = service.score(model.to(device), rows, batches, device)
    np.savez_compressed(MULTI/f"{split}.npz", ids=[r.id for r in rows], classes=CLASSES, **scores)


def rescore(rows, pool, split, device):
    model, tok = restore(READER)
    examples = [encode(r, tok, Format()) for r in rows]
    bargain.infer(model.to(device), device, READER, split, rows, examples, pool)


def prepare(split, device):
    rows = dataset(split)
    paths = [candidates(split), VERIFY/f"{split}_verified.jsonl", MULTI/f"{split}.npz",
             ROLES/f"{split}.npz", READER/f"{split}.npz", VERIFY/f"{split}_local_json.jsonl"]
    if any(p.exists() for p in paths):
        raise FileExistsError("Use a fresh run directory. To reuse cached evidence run pipeline.ensemble.")
    extract(BASE, rows, candidates(split), device)
    pool = original(split, rows)
    score_split(BASE, DATA, VERIFY, device, split)
    for fn in (classify, score_service, rescore):
        gc.collect()
        torch.cuda.empty_cache()
        fn(rows, pool, split, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("models","votes"))
    p.add_argument("split", choices=("cal","val","test"))
    args = p.parse_args()
    if args.step == "models":
        prepare(args.split, torch.device("cuda"))
    else:
        collect(args.split, None)
