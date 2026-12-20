"""Rebuild the eight-class initializer without the Services chats scored in each fold."""
import gc
import json
from hashlib import sha256
from pathlib import Path

import torch

from price.candidates import partitions as split_train
from price.run import file_hash
from . import roles
from .paths import BASE, DATA, ROLES
from .service_experiment import partitions

ROOT = Path("runs/service_roberta")


def services(rows):
    return [r for r in rows if r.vertical == "Services"]


def initializer(held, fold, examples, labels):
    """Reuse the original weights only for examples outside the entire fit set."""
    if len(examples) != len(labels):
        raise ValueError("Unaligned warm-up corpus")
    subset = [(m, y) for m, y in zip(examples, labels) if m.cid not in held]
    if not subset:
        raise ValueError("Empty initializer data")
    items, y = zip(*subset)
    raw = json.dumps([(m.key, label) for m, label in subset]).encode()
    return items, y, {"fold": fold, "n": len(items), "order": sha256(raw).hexdigest(),
                      "held": sha256(json.dumps(sorted(held)).encode()).hexdigest()}


def fold_path(i):
    return ROOT / f"init_{i}"


def corpus(train):
    examples = roles.load_mentions(roles.TRAIN)
    labels = roles.labels("focus_train", examples)
    if {m.cid for m in examples} - {row.id for row in train}:
        raise ValueError("The previous role model contains non-training chats")
    return examples, labels


def verify_init(folder, meta):
    record = json.loads((folder / "fold.json").read_text(encoding="utf-8"))
    if record != dict(meta, model=file_hash(folder / "model.safetensors")):
        raise ValueError(f"Different warm-up inputs or weights in {folder}")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    torch.set_num_threads(4)
    train, _ = split_train(BASE, DATA)
    items, labels = corpus(train)
    rows = services(train)
    print("fit", len(rows), "old Services mentions", sum(m.vertical == "Services" for m in items), flush=True)
    if not (ROLES / "model.safetensors").exists():
        raise FileNotFoundError("Run pipeline.train roles first")
    for i, held in enumerate(partitions(rows)):
        subset, y, meta = initializer(held, i, items, labels)
        dest = fold_path(i)
        if (dest / "fold.json").exists():
            verify_init(dest, meta)
            continue
        dest.mkdir(exist_ok=True, parents=True)
        print("warmup", i, len(subset), "held chats", len(held), flush=True)
        roles.neural_fit(dest, subset, y)
        meta["model"] = file_hash(dest / "model.safetensors")
        (dest / "fold.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
