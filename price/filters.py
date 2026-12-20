"""Local candidate vetoes. Preserve original strings and retain other offers in a chat."""
from dataclasses import dataclass
import re

from .meaning import NUM

# A bare "м" or "т" can stand for millions or thousands. "за метр" can be a valid rate.
UNIT = re.compile(
    r"^\s*[-–]?\s*(?:[мm]\s*(?:[²³]|[23])|(?:кв|куб)\.?\s*(?:м(?:етр\w*)?|[23])?|"
    r"(?:квадрат|метр|сотк|сото|гектар|километр|сантиметр|миллиметр|килограмм|литр|"
    r"штук|человек|пассажир|комнат|этаж|минут|час|суток|дней|год|месяц)\w*|"
    r"мм|см|км|кг|квт|вт|гб|gb|шт|чел|мин|ч|лет|дня|день|процент\w*)(?!\w)|^\s*%")
RANGE = re.compile(r"^\s*[-–—хx×*]\s*\d+(?:[.,]\d+)?")
CALENDAR = re.compile(
    r"(?<!\d)(?:(?:[01]?\d|2[0-3]):[0-5]\d|"
    r"(?:0?[1-9]|[12]\d|3[01])[./](?:0?[1-9]|1[0-2])[./](?:19|20)\d{2})(?!\d)")
MONTH = re.compile(r"^\s*(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\b")
PRICE_END = re.compile(
    r"^\s*(?:(?:тыс(?:яч[аиу]?)?|тыщ\w*|млн|миллион\w*|[тkк])\b\.?\s*)?"
    r"(?:(?:руб(?:л(?:ей|ь|я))?|р)\b\.?|₽)?")
BROAD = re.compile(r"\b(?:много(?:вато)?|дорого(?:вато)?|выходит|не (?:по карману|потяну|укладываюсь|устроит))\b")
REJECT = re.compile(
    r"^[\s,–—-]*(?:(?:это|уже|мне|меня|нас|для (?:меня|нас)|я|мы|нам|как-то|будет|слишком|очень|"
    r"явно|ну|пока|точно|стоит|получается)\s+){0,5}"
    r"(?:(?:выход\w*|выйдет|вылез\w*)\s+за (?:рамк\w*|предел\w*)\s+(?:\w+\s+)?бюджет\w*|"
    r"(?:больше|выше|сверх|дороже)\s+(?:\w+\s+)?бюджет\w*|"
    r"не\s+(?:по карману|потян\w*|укладыва\w*|подходит|устроит|устраива\w*|"
    r"смогу (?:заплатить|отдать|потянуть)|по силам)|"
    r"дорого(?:вато)?|много(?:вато)?)\b")
BEFORE = re.compile(
    r"\b(?:не (?:могу|смогу|готов[аы]?) (?:заплатить|платить|выделить|потратить)|"
    r"не потяну|не укладываюсь в|(?:дороговато|многовато) выходит|"
    r"у меня не выйдет на)\s*$")
QUESTION = re.compile(r"\b(?:вам|вас|тебе|тебя)\b")


def unit_reason(text, a, b):
    suffix = text[b:]
    # "штук" also means thousands in bargaining. "мб" often stands for "может быть".
    if re.match(r"^\s*штук[ауи]?\s+(?:забер|возьм|предлаг|отда|купл)", suffix):
        return ""
    if UNIT.match(suffix) or MONTH.match(suffix):
        return "unit"
    match = RANGE.match(suffix)
    if match and UNIT.match(suffix[match.end():]):
        return "range_unit"
    if any(m.start() <= a and b <= m.end() for m in CALENDAR.finditer(text)):
        return "date_time"
    return ""


def rejection(text, a, b):
    left = text[:a].rstrip()
    right = text[b:]
    right = right[PRICE_END.match(right).end():]
    hit = REJECT.match(right)
    if hit:
        if re.match(r"[\s,]*(?:но|ладно|да)\s+(?:давайте|беру|соглас|забер|купл)", right[hit.end():]):
            return ""
        # "Вас 10 не устроит?" and "10 не устроит?" are often bids.
        if QUESTION.search(left[-22:]) or re.match(r"\s*\?", right[hit.end():]):
            return ""
        if re.search(r"\bне\s*$", left) or re.match(r"\s+(?:ли|не)\b", right[hit.end():]):
            return ""
        return "after"
    if BEFORE.search(left):
        return "before"
    return ""


@dataclass(frozen=True)
class Evidence:
    units: str = ""
    refusal: str = ""
    broad: bool = False


def inspect(row, candidate):
    seller, source = row.messages[candidate.message]
    if seller or source[candidate.start:candidate.end] != candidate.text:
        raise ValueError("Invalid source for filter")
    text = source.lower().replace("ё", "е")
    # Keep offsets in the original text. A multi-amount candidate is blocked only
    # when all its numeric mentions fail the same check.
    spans = [m.span() for m in NUM.finditer(source)
             if m.start() < candidate.end and m.end() > candidate.start]
    if not spans:
        return Evidence(broad=bool(BROAD.search(text)))
    units = [unit_reason(text, a, b) for a, b in spans]
    refusals = [rejection(text, a, b) for a, b in spans]
    return Evidence(units[0] if all(units) else "", refusals[0] if all(refusals) else "",
                    bool(BROAD.search(text)))
