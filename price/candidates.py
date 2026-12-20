"""Materialize held-out reader candidates without changing the saved baseline."""
import json
import math
from dataclasses import asdict
from pathlib import Path

from .data import read_chats, split_train
from .metrics import Candidate
from .run import file_hash
from .spans import Format, encode


def partitions(reader: Path, data: Path):
    info = json.loads((reader / "training.json").read_text(encoding="utf-8"))
    args = info["arguments"]
    for split in ("train", "val"):
        if info[f"{split}_sha256"] != file_hash(data / f"{split}.csv"):
            raise ValueError(f"{split} differs from the original reader input")
    raw = read_chats(data / "train.csv", labeled=True, allow_duplicates=True)
    val = read_chats(data / "val.csv", labeled=True)
    train, calibration = split_train(raw, val, args["calibration"], args["seed"])
    if len(calibration) != info["counts"]["calibration"]:
        raise ValueError("Calibration split has changed")
    return train, calibration


def save_options(path, rows, options):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            rec = dict(chat_id=r.id, vertical=r.vertical, candidates=[asdict(c) for c in options[r.id]])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_options(path, rows):
    index = {r.id: r for r in rows}
    options = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = rec["chat_id"]
            if cid in options or cid not in index or index[cid].vertical != rec["vertical"]:
                raise ValueError(f"Unmatched candidate group: {cid}")
            chat = index[cid]
            choices = [Candidate(**v) for v in rec["candidates"]]
            if len(set(c.text for c in choices)) != len(choices):
                raise ValueError(f"Repeated candidate: {cid}")
            for c in choices:
                if not 0 <= c.message < len(chat.messages) or not math.isfinite(c.score):
                    raise ValueError(f"Invalid candidate: {cid}")
                seller, text = chat.messages[c.message]
                if seller or not 0 <= c.start < c.end <= len(text) or text[c.start:c.end] != c.text:
                    raise ValueError(f"Invalid buyer substring: {cid}")
            options[cid] = choices
    if options.keys() != index.keys():
        raise ValueError("Missing candidate groups")
    return options


def extract(reader, rows, dest, device, *, top=5):
    from .model import restore
    from .reader import predict

    cfg = json.loads((reader / "reader.json").read_text(encoding="utf-8"))
    args = json.loads((reader / "training.json").read_text(encoding="utf-8"))["arguments"]
    fmt = Format(**cfg["format"])
    model, tok = restore(reader)
    model.to(device)
    examples = [encode(r, tok, fmt) for r in rows]
    options = predict(model, examples, fmt.width, device, args["tokens"], args["batch_size"], top=top)
    save_options(dest, rows, options)
    return options
