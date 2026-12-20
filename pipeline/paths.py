"""One explicit split at a time. Training never requires the hidden split."""
from pathlib import Path

from price.candidates import partitions, read_options
from price.data import read_chats

DATA = Path("data")
BASE = Path("runs/baseline")
VERIFY = Path("runs/verify")
MEANING = Path("runs/meaning")
ROLES = MEANING / "roberta_weak"
MULTI = Path("runs/multitask/role")
READER = Path("runs/reader_bargain_replay/bargain_805")
NETWORKS = Path("runs/fusion/scores")
OUTPUT = Path("runs/solution")


def dataset(split):
    if split == "cal":
        return partitions(BASE, DATA)[1]
    if split not in ("val", "test"):
        raise ValueError(split)
    return read_chats(DATA / f"{split}.csv", labeled=split=="val")


def candidates(split):
    return (VERIFY if split == "cal" else BASE) / f"{split}_candidates.jsonl"


def original(split, rows):
    return read_options(candidates(split), rows)
