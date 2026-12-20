"""Map candidates to mentions. No targets, rank, reader or verifier scores in model inputs."""
import re
from dataclasses import dataclass

ROLES = {"A": "offer", "B": "budget", "C": "resale", "D": "ask_price",
         "E": "reported", "F": "partial_cost", "G": "non_price", "H": "unclear"}
NUM = re.compile(r"\d+(?:[.,]\d+|[ \u00a0]\d{3}(?!\d))*")
SPELLED = re.compile(r"(?i)\b(?:тыся[чщ]\w*|тыщ\w*|сот(?:н\w*|ен)|полтор\w*|миллион\w*|пятьсот|сто|двести|триста|пятихат\w*)\b")
MASK = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")
SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Mention:
    cid: str
    vertical: str
    message: int
    start: int
    end: int
    left: str
    value: str
    right: str

    @property
    def key(self):
        return f"{self.cid}:{self.message}:{self.start}:{self.end}"

    def render(self):
        return f"{self.vertical}\n{self.left}【{self.value}】{self.right}"


def mention(row, candidate):
    """Same role for '12', '12к' and 'за 12к' from the same amount occurrence."""
    side, text = row.messages[candidate.message]
    if side or text[candidate.start:candidate.end] != candidate.text:
        raise ValueError("Invalid source for amount")
    matches = [m for m in NUM.finditer(text)
               if m.start() < candidate.end and m.end() > candidate.start]
    if matches:
        # A span covering multiple figures gets the role of its first number.
        start, end = matches[0].span()
    elif SPELLED.search(candidate.text):
        start, end = candidate.start, candidate.end
    else:
        return None

    def clean(line):
        return SPACE.sub(" ", MASK.sub(" ", line)).strip()

    def turn(i):
        speaker, line = row.messages[i]
        return ("П " if speaker else "Б ") + clean(line)

    mid = candidate.message
    before = [turn(i) for i in range(max(mid-4, 0), mid)]
    after = [turn(i) for i in range(mid+1, min(mid+4, len(row.messages)))]
    left = "\n".join(before + ["Б " + clean(text[:start]) + (" " if text[:start].endswith(" ") else "")])
    right = "\n".join([(" " if text[end:].startswith(" ") else "") + clean(text[end:]), *after])
    return Mention(row.id, row.vertical, mid, start, end, left[-300:], text[start:end], right[:240])


def index_mentions(rows, options):
    by_key, mapping = {}, {}
    for r in rows:
        keys = []
        for c in options[r.id]:
            m = mention(r, c)
            if m:
                by_key[m.key] = m
            keys.append(m.key if m else None)
        mapping[r.id] = keys
    return by_key, mapping
