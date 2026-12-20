"""Input, grouped splitting and strict submission validation."""
import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


@dataclass(frozen=True)
class Chat:
    id: str
    vertical: str
    messages: tuple[tuple[bool, str], ...]
    target: str | None = None

    @property
    def positive(self):
        return self.target not in (None, NONE)


def read_chats(path: Path, *, labeled: bool, allow_duplicates=False):
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        columns = ["chat_id", "vertical", "payload"] + (["target"] if labeled else [])
        if reader.fieldnames != columns:
            raise ValueError(f"{path}: expected columns {columns}")
        for row in reader:
            cid = row["chat_id"]
            if not cid or (cid in seen and not allow_duplicates):
                raise ValueError(f"Empty or repeated chat_id: {cid!r}")
            seen.add(cid)
            if row["vertical"] not in VERTICALS or (labeled and not row["target"]):
                raise ValueError(f"Bad vertical or target in chat {cid}")
            msgs = tuple((m["side"], m["text"]) for m in json.loads(row["payload"]))
            if not all(type(role) is bool and isinstance(text, str) for role, text in msgs):
                raise ValueError(f"Invalid message in chat {cid}")
            rows.append(Chat(cid, row["vertical"], msgs, row.get("target")))
    if not rows:
        raise ValueError(f"Empty file: {path}")
    return rows


def split_train(rows, validation, fraction, seed):
    """Deduplicate texts, exclude ambiguous labels and all validation overlaps."""
    if not 0 < fraction < 1:
        raise ValueError("Calibration fraction must be in (0, 1)")
    excluded = {r.messages for r in validation}
    by_id, groups = defaultdict(list), defaultdict(list)
    for r in rows:
        by_id[r.id].append(r)
    for same_id in by_id.values():
        if len(set(same_id)) == 1 and same_id[0].messages not in excluded:
            groups[same_id[0].messages].append(same_id[0])
    strata = defaultdict(list)
    for copies in groups.values():
        if len({(r.vertical, r.target) for r in copies}) == 1:
            r = copies[0]
            strata[r.vertical, r.positive].append(r)
    rng = random.Random(seed)
    train, calibration = [], []
    for key in sorted(strata):
        part = strata[key]
        rng.shuffle(part)
        n = round(len(part) * fraction)
        calibration.extend(part[:n])
        train.extend(part[n:])
    return train, calibration


def check_submission(path, chats):
    by_id = {r.id: r for r in chats}
    if len(by_id) != len(chats):
        raise ValueError("Duplicate input chat_id")
    answers = {}
    with Path(path).open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Wrong header")
        for cid, value in reader:
            if cid not in by_id or cid in answers:
                raise ValueError(f"Unexpected or repeated chat_id: {cid}")
            if not value or value != value.strip():
                raise ValueError(f"Empty or untrimmed answer: {cid}")
            if value != NONE and not any(not seller and value in s for seller, s in by_id[cid].messages):
                raise ValueError(f"Answer outside buyer messages: {cid}")
            answers[cid] = value
    if answers.keys() != by_id.keys():
        raise ValueError("Missing chat_id")
    return answers


def write_submission(path: Path, chats, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r.id, predictions[r.id]) for r in chats)
    if check_submission(tmp, chats) != predictions:
        raise ValueError("Submission changed on CSV round trip")
    tmp.replace(path)
