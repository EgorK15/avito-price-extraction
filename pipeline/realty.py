"""Handle repeated spans, alternative rentals, trade-ins and monetary limits."""
import re

from price.data import NONE
from price.price_context import correction
from price.service_context import Edit, normalize, PRICE

RENT = re.compile(r"\b(?:сда(?:ть|дите|ет\w*)|сн(?:ять|им\w*)|аренд\w*|проживани\w*)\b")
TERM = re.compile(r"\bна \d+ (?:мес(?:яц\w*)?\.?) по$")
INCLUSIVE = re.compile(r"^(?:включительно|с учетом|включая|со всеми|все включено)\b")
TRADE = re.compile(r"\b(?:обмен\w*|меняю|обменя\w*)\b")
CAR = re.compile(r"\b(?:машин\w*|авто\w*|транспорт\w*|автомобил\w*)\b")
VALUE = re.compile(r"оценива|сколько стоит|какова стоимость|во сколько оцен")
INSTALLMENTS = re.compile(r"взнос|доплат|рассрочк|залог|предоплат|брон|аванс")
LEVEL = {
    "repeated_span": "A", "relative_price": "A", "declined_for_alternative": "A",
    "rent_term": "A", "rent_accepted": "A",
    "trade_value": "B", "trade_plus": "B", "rent_inclusive": "B", "cash_limit": "B",
    "currency_after_question": "C",
}


def recovery(row, top, buyer):
    if not PRICE.fullmatch(top.text) or INSTALLMENTS.search(buyer):
        return None
    seller, line = row.messages[top.message]
    if seller or line[top.start:top.end] != top.text:
        return None
    left, right = normalize(line[:top.start]), normalize(line[top.end:])
    if RENT.search(buyer):
        if TERM.search(left) and not right.strip(" .!?"):
            return Edit(top.text, "rent_term")
        if left.endswith("если по") and re.match(r"^(?:меня|нас) устраивает\b", right):
            return Edit(top.text, "rent_accepted")
    if (re.search(r"\bза$", left) and INCLUSIVE.match(right)
            and re.search(r"\b(?:возможно|договоримся|готовы|сдадите)\b", right)):
        return Edit(top.text, "rent_inclusive")
    if re.search(r"\b(?:не подходит|дорого\w*)\W+на руках$", left) and not right.strip(" .!?"):
        return Edit(top.text, "cash_limit")
    return None


def inspect(row, old, pool):
    if row.vertical != "Realty" or not pool:
        return None
    edit = correction(row, old, pool)
    if edit:
        return edit
    buyer = " ".join(normalize(m) for side, m in row.messages if not side)
    if old == NONE:
        return recovery(row, pool[0], buyer)
    if re.search(r"\?\s*₽$", old):
        short = old.split("?")[0].strip()
        if PRICE.fullmatch(short) and any(c.text == short for c in pool):
            return Edit(short, "currency_after_question")
    seller = " ".join(normalize(m) for side, m in row.messages if side)
    mentions = [m for side, m in row.messages if not side and old in m]
    if not TRADE.search(buyer + " " + seller) or len(mentions) != 1:
        return None
    # Leave exchanges that develop into a separate cash purchase alone.
    if re.search(r"наличн|за деньги|готов купить|куплю за", buyer):
        return None
    previous = ""
    for side, msg in row.messages:
        if not side and msg == mentions[0]:
            break
        if side and normalize(msg):
            previous = normalize(msg)
    if CAR.search(previous) and VALUE.search(previous) and TRADE.search(buyer):
        return Edit(NONE, "trade_value")
    if (re.search(re.escape(old) + r"\s*\+\s*[а-яёa-z]", mentions[0], re.I)
            and TRADE.search(seller) and not re.search(r"коммунал|жку|счетчик|\bку\b", buyer)):
        return Edit(NONE, "trade_plus")
    return None
