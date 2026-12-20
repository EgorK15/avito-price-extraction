"""All number occurrences in Services train, in stable source order."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re

from price.data import read_chats
from price.meaning import MASK, NUM

DEST = Path("runs/service_roles")
LABELS = Path(__file__).with_name("service_labels.json")
ROLES = dict(A="offer", B="budget", C="resale", D="price_question", E="reported",
             F="partial", G="provider_price", H="unclear", I="list_index", J="identifier",
             K="technical", L="time", M="quantity", N="percent", O="rejected",
             P="finance", T="temperature")
WORD = (r"(?:ноль|нул[яю]|од(?:ин|на|но|ну|ного|ной)|дв(?:а|е|ух|ум)|три|тр[её]х|четыр[её]х?|"
        r"пят[ьи]|шест[ьи]|сем[ьи]|восем[ьи]|девят[ьи]|десят[ьи]|"
        r"(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцат[ьи]|"
        r"двадцать|тридцать|сорок|полтинник|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|"
        r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
        r"полтор[аы]|пару|тысяч[ауией]?|тыщ[ауи]?|сот(?:ню|ня|ни|ен|ку|ка)|"
        r"миллион(?:а|ов)?|лям(?:а|ов)?|пятихат(?:ка|ку)|косар(?:ь|я|ей))")
WORDS = re.compile(rf"(?iu)\b{WORD}(?:[ \t]+{WORD})*\b")
SCALE = re.compile(r"^(?:тыс|тыщ|миллион|лям|косар)", re.I)


@dataclass(frozen=True)
class Number:
    message: int
    start: int
    end: int
    seller: bool
    value: str


def numbers(row):
    for i, (side, raw) in enumerate(row.messages):
        text = MASK.sub(lambda m: " " * len(m[0]), raw)
        parts = list(NUM.finditer(text))
        for m in WORDS.finditer(text):
            if SCALE.match(m[0]) and text[:m.start()].rstrip()[-1:].isdigit():
                continue
            parts.append(m)
        for m in sorted(parts, key=lambda x: x.start()):
            yield Number(i, m.start(), m.end(), side, m[0])


def source():
    seen = set()
    for r in read_chats(Path("data/train.csv"), labeled=True, allow_duplicates=True):
        if r.vertical != "Services" or r.messages in seen:
            continue
        seen.add(r.messages)
        chat = replace(r, target=None, id="")
        yield chat, list(numbers(chat))


def signature(data):
    h = sha256()
    for row, spans in data:
        offsets = [(m.message, m.start, m.end) for m in spans]
        h.update(json.dumps([row.messages, offsets], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def decode(data, packed):
    """Reject stale labels even if two occurrences happen to have identical text."""
    if signature(data) != packed["order_sha256"]:
        raise ValueError("Services train content or mention order changed")
    codes = "".join(packed["codes"])
    if len(codes) != sum(len(ms) for _, ms in data) or set(codes) - ROLES.keys():
        raise ValueError("Invalid Services annotations")
    index = {}
    offset = 0
    for row, spans in data:
        group = {}
        for m in spans:
            role = codes[offset]
            if (m.seller and role in "ABCDO") or (not m.seller and role == "G"):
                raise ValueError("Speaker does not match the annotated role")
            group[m.message, m.start, m.end] = role
            offset += 1
        if len(group) != len(spans) or row.messages in index:
            raise ValueError("Duplicate mention or conversation")
        index[row.messages] = group
    return index


def annotations():
    return decode(list(source()), json.loads(LABELS.read_text(encoding="utf-8")))
