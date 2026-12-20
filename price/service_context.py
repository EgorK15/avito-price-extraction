"""Conservative, inspectable Service price cues. No access to targets or IDs."""
import re
from dataclasses import dataclass

from .data import NONE
from .meaning import MASK

PRICE = re.compile(r"\d+(?:[.,]\d+|[ \u00a0]\d{3})*(?:\s*(?:тыс(?:яч[аиу]?)?|млн|миллион\w*|[ткk]))?(?:\s*(?:руб\w*|₽|р))?\.?", re.I)
QUESTION = re.compile(r"\b(?:цен[аеу]|по цене|за сколько|сколько (?:вы )?хотите|какую сумму (?:хотите|просите))\b")
REACTION = re.compile(r"\b(?:дорог(?:о|овато)|не ?плохая цена|за такую (?:цену|сумму)|невыгодно|нерентабельно)\b")
ASK = re.compile(r"(?:\b(?:желаемая|моя|своя) цена|\b(?:вижу|назову) цену|\bпо цене (?:планирую|хочу)|\bцену (?:вижу|планирую))\s*[:—-]?\s*$")
SALE = re.compile(r"\b(?:продать|продам|прода[ею]\w*|скуп\w*|выкуп\w*|купим|на разбор|покупаем|сколько хотите|забер[еу]\w*)\b")
NEGATION = re.compile(r"^[\s,–—-]*(?:(?:мы|я|нам|это|уже|точно|даже|такое|просто)\s+){0,3}не (?:осил\w*|вытян\w*)\b")
EVALUATION = re.compile(r"\b(?:думаю|считаю|считал[аи]?|думал[аи]?|по-моему)\s*[,—-]?\s*(?:что\s+)?за\s*$")
ESTIMATE = re.compile(r"\b(?:рассчитывал[аи]?|думал[аи]?|планировал[аи]?)\s+(?:что )?(?:будет )?в райо?не\s*$")
LOAN = re.compile(r"\b(?:взять|оформить|выда(?:ть|дите)|получить|одобрить)\s+(?:мне |нам )?(?:кредит|ипотеку|за[её]м|займ|ссуду)(?:\s+(?:на|около|до|в размере|на сумму))?[\s+±—-]*$")
DOC = re.compile(r"\b(?:форм[аыуе]|справк[уаие]|бланк|заявк[уаи]|заказ\s*№|документ\s*№)\s*(?:№|номер)?\s*$")
ITEM = re.compile(r"(?m)^\s*(\d{1,2})[.)]?\s+(?=[а-я])")


@dataclass(frozen=True)
class Edit:
    price: str
    reason: str


def normalize(text):
    return re.sub(r"\s+", " ", MASK.sub(" ",text.lower().replace("ё","е"))).strip()


def blocked(line, start, end):
    left, right = normalize(line[:start]), normalize(line[end:])
    if DOC.search(left) and line[start:end].isdigit() and not re.match(r"^(?:₽|руб|тыс)",right):
        return "document_number"
    if NEGATION.match(right) and not re.match(r"^.*не (?:осил\w*|вытян\w*)\s*\?",right) and not re.search(r"\b(?:вы|ты|вам)\b",left[-18:]):
        return "cannot_afford"
    if re.fullmatch(r"(?:ого[,! ]+|ну )?(?:не ?хило|дороговато|ничего себе|ого|слишком дорого)[,!\s—-]*",left) and not right.strip("!?.,) "):
        return "price_reaction"
    if LOAN.search(left) and not re.search(r"(?:куплю|возьму|готов|продадите|за эту сумму|согласны)",right):
        return "loan_principal"
    if (re.search(r"\bбюджет\w*\s*(?:был|составлял)?\s*$",left)
            and re.search(r"\b(?:был[аи]? (?:запуск|реклам\w*|кампани\w*)|запускал[аи]?|потратил[аи]?|раньше тратил[аи]?)\b",left)
            and re.search(r"\b(?:потратил\w*|было|были|ушл[ои]|закончился)\b",right)):
        return "past_spend"
    items = list(ITEM.finditer(line.lower()))
    if len(items)>=3 and [int(x[1]) for x in items]==sorted({int(x[1]) for x in items}):
        if any(m.span(1)==(start,end) for m in items):
            return "list_index"
    return ""


def explicit(row, c):
    seller,msg = row.messages[c.message]
    if seller or msg[c.start:c.end]!=c.text or not PRICE.fullmatch(c.text):
        return ""
    left, right = normalize(msg[:c.start]), normalize(msg[c.end:])
    if right[:1].isdigit() or left[-1:].isdigit():
        return ""
    if EVALUATION.search(left) and re.match(r"^(?:это |вполне )*(?:норма|нормально|адекватно|справедливо)\s*[.!)]*$",right):
        return "acceptable"
    if ESTIMATE.search(left) and re.fullmatch(r"(?:будет|выйдет|получится)?[.!)]*",right):
        return "expected_budget"
    if ASK.search(left) and not right.strip(".,!) ") and any(s and SALE.search(normalize(t)) for s,t in row.messages):
        return "asking_price"
    if not left and not right.strip(".,! "):
        before = next(((s,normalize(t)) for s,t in reversed(row.messages[:c.message]) if normalize(t)),None)
        after = next(((s,normalize(t)) for s,t in row.messages[c.message+1:] if normalize(t)),None)
        if (before and after and before[0] and after[0] and QUESTION.search(before[1])
                and not re.search(r"штраф|скидк|доставк|доплат|залог|предоплат",before[1])
                and REACTION.search(after[1]) and any(SALE.search(normalize(t)) for _,t in row.messages)):
            return "price_reply"
    return ""


def proposal(row, answer, candidates):
    if row.vertical!="Services":
        return None
    if answer!=NONE:
        reasons = []
        for seller,msg in row.messages:
            if seller:
                continue
            for m in re.finditer(r"(?<!\d)"+re.escape(answer)+r"(?!\d)",msg):
                reasons.append(blocked(msg,*m.span()))
        # Keep a literal also present as an independent offer elsewhere.
        if reasons and all(reasons):
            return Edit(NONE,reasons[0])
        return None
    offers = {}
    for c in candidates:
        reason = explicit(row,c)
        if reason:
            offers[c.text]=reason
    if len(offers)==1:
        price,reason = next(iter(offers.items()))
        return Edit(price,reason)
    return None
