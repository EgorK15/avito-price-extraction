"""Narrow checks for repeated prices, relative changes and rejected rental quotes."""
import re

from .data import NONE
from .meaning import NUM
from .service_context import Edit, PRICE, normalize

CHANGE = re.compile(
    r"\b(?:скидк[аиуеой]+\s+(?:в(?: размере)?|на)|"
    r"(?:поднять|подняли|повысить|увеличить|снизить|опустить)\s+цен[уыа]\s+на)\s*$"
)
NO = re.compile(r"\b(?:нет(?: конечно)?|нет спасибо|конечно нет|не интересно|не соглас(?:ен|на|ны))\W+за$")
ALTERNATIVE = re.compile(r"^(?:(?:я|мы|лучше|уже|могу|можем|и)\s+){0,4}(?:в (?:отеле|гостинице|хостеле)|другую (?:квартиру|комнату))\s+"
                         r"(?:пожив\w*|сним\w*|найд\w*|заброниру\w*)")


def correction(row, answer, candidates):
    if answer == NONE:
        return None
    if candidates:
        top = candidates[0].text
        if (len(answer) > 2*len(top)+8 and PRICE.fullmatch(top)
                and answer.startswith(top) and answer.endswith(top)):
            middle = answer[len(top):-len(top)]
            if (not NUM.search(middle) and re.search(r"[а-яё]{3,}", middle, re.I)
                    and not middle[0].isalnum() and not middle[-1].isalnum()):
                return Edit(top, "repeated_span")
    if row.vertical != "Realty" or not PRICE.fullmatch(answer):
        return None
    flags = []
    for seller, text in row.messages:
        if seller:
            continue
        for match in re.finditer(r"(?<!\d)"+re.escape(answer)+r"(?!\d)",text):
            left, right = normalize(text[:match.start()]), normalize(text[match.end():])
            if CHANGE.search(left):
                flags.append("relative_price")
            elif NO.search(left) and ALTERNATIVE.search(right):
                flags.append("declined_for_alternative")
            else:
                return None
    return Edit(NONE,flags[0]) if flags else None
