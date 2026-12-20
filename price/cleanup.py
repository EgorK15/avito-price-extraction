"""Conservative boundary changes. Every result is sliced from a buyer message."""
import re
from dataclasses import replace

from .data import NONE

NUMBER = r"\d+(?:(?:[.,]\d+)|(?:[ \u00a0]\d{3}(?!\d)))*"
SCALE = r"(?:тысяч(?:и|у|а)?|тыс|тыщ|миллион(?:а|ов)?|млн|лям(?:а|ов)?|[ктk])"
MONEY = r"(?:рублей|рубля|рубль|руб|р|₽)"
SPACE = r"[ \t\u00a0]*"
SUFFIX = re.compile(rf"{SPACE}(?:\.?{SPACE}{MONEY}|{SCALE}(?:\.?{SPACE}{MONEY})?)(?!\w)", re.I)
PREFIX = re.compile(r"(?<!\w)(?:тысяч|тыс|тыщ|миллионов|млн)\.?[ \u00a0]+$", re.I)
TAIL = re.compile(r"(?:\s*/\s*|\s+(?:[зхн]а|в)\s+)(?:час|сутки|месяц|мес|день|штуку|шт)\.?$", re.I)
LEAD = re.compile(r"^(?:(?:до|за|максимум|бюджет|предлагаю)\s+)+(?=\d)", re.I)
COMPOUND = re.compile(r"(?:т|тыс|млн)\.\s*(?:р|руб)$", re.I)

RULES = ("strip_dot", "dot_context", "prefix", "suffix", "trim", "richer")
COMBINED = ("trim", "prefix", "suffix", "richer", "dot_context")


def edit(row, candidate, group, rule):
    c = candidate
    seller, source = row.messages[c.message]
    if seller or source[c.start:c.end] != c.text:
        raise ValueError("Invalid input span")
    a, b = c.start, c.end
    before, after = source[:a], source[b:]
    if rule == "strip_dot":
        b -= int(c.text.endswith("."))
    elif rule == "dot_context":
        # A period inside a compound abbreviation may be part of the price.
        compound = COMPOUND.search(c.text.rstrip("."))
        if c.text.endswith(".") and not compound and (
                not after.strip() or after.startswith(("\n", "\r")) or after.lstrip()[:1].isupper()):
            b -= 1
        elif compound and not c.text.endswith(".") and after.startswith("."):
            b += 1
    elif rule == "prefix":
        m = PREFIX.search(before)
        if m and re.fullmatch(NUMBER, c.text) and not before[:m.start()].rstrip()[-1:].isdigit():
            a = m.start()
    elif rule == "suffix":
        if re.fullmatch(NUMBER, c.text):
            m = SUFFIX.match(after)
        elif re.fullmatch(rf"{NUMBER}{SPACE}{SCALE}\.?", c.text, re.I):
            m = re.match(rf"{SPACE}{MONEY}(?!\w)", after, re.I)
        else:
            m = None
        if m:
            b += m.end()
    elif rule == "trim":
        left, right = LEAD.match(c.text), TAIL.search(c.text)
        if left:
            a += left.end()
        if right and re.search(r"\d", c.text[:right.start()]):
            b = c.start + right.start()
    elif rule == "richer":
        # Another occurrence may give the same digits with their intended unit.
        if re.fullmatch(NUMBER, c.text):
            for other in group:
                if not other.text.startswith(c.text) or not SUFFIX.fullmatch(other.text[len(c.text):]):
                    continue
                is_seller, msg = row.messages[other.message]
                if not is_seller and msg[other.start:other.end] == other.text:
                    return other
    else:
        raise ValueError(rule)
    if a >= b or not source[a:b].strip() or source[a:b] != source[a:b].strip():
        return c
    return replace(c, start=a, end=b, text=source[a:b])


def apply_rules(rows, options, predictions, rules):
    result = dict(predictions)
    for row in rows:
        text = predictions[row.id]
        if text == NONE:
            continue
        group = options[row.id]
        candidate = next(c for c in group if c.text == text)
        for rule in rules:
            candidate = edit(row, candidate, group, rule)
        result[row.id] = candidate.text
    return result
