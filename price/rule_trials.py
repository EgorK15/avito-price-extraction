"""Independent candidate checks. No chat identifiers, labels or model fitting."""
import re

from .cleanup import edit, COMPOUND
from .data import NONE
from .filters import unit_reason
from .meaning import NUM
from .service_context import PRICE, normalize

DESCRIPTIONS = {
    "compound_dot": "Вернуть точку в т.р. и тыс. руб.",
    "thousand_dot": "Добавить точку в т.р. при отсутствии отдельной короткой записи",
    "simple_dot": "Снять точку после простой валюты",
    "prefix": "Добавить разряд перед числом",
    "suffix": "Добавить разряд или валюту после числа",
    "words_currency": "Вернуть валюту после числа прописью",
    "clipped": "Убрать текст между числами при повторе цены",
    "split_word": "Убрать последнюю букву, если это начало слова",
    "form": "Исключить порядковые номера и формальные единицы в анкетах",
    "units": "Отсечь размер, количество, время и модель",
    "price_query": "Исключить вопрос об уже указанной стоимости",
    "installment": "Отсечь аванс, первый взнос или часть платежа",
    "shortfall": "Отсечь недостающую сумму",
    "discount": "Отсечь сумму скидки",
    "exchange": "Отсечь доплату за обмен",
    "reported": "Отсечь найденную или предложенную кем-то цену",
    "negative": "Отсечь отказ и ироническую реакцию на стоимость",
    "later": "Повысить до более поздней прямой ставки",
    "earlier": "Вернуть более высокую раннюю ставку",
    "resale": "Выбрать большую сумму при обратном выкупе",
    "maximum": "Максимум из похожих чисел без проверки контекста",
    "restore": "Вернуть другую явную ставку после исключения лишней суммы",
    "ceiling": "Восстановить явно обозначенный бюджет",
    "range": "Восстановить верхнюю границу диапазона",
    "accept": "Восстановить цену при явном согласии после возражения",
    "rent": "Восстановить приемлемую аренду",
    "rent_intent": "Ставка аренды с явным намерением снять или договориться",
    "money_limit": "Бюджет без сроков, характеристик и затрат на ремонт",
    "offer": "Восстановить явную ставку после отказа модели",
    "sale_reply": "Краткий ответ на вопрос о выкупе",
}

EXCHANGE = re.compile(r"обмен|бартер|допла[тч]|меняю|поменя")
SALE = re.compile(r"выкуп|скуп|хочу продать|продаю|за сколько забер|купите у меня|принимаете|заберете|покупаете")
BUDGET = re.compile(r"бюджет|какую сумму|рассчитыва|лимит|уложиться|в пределах|на руках|по деньгам")
RENT = re.compile(r"сн(?:ять|им)|сда(?:ть|дите|ет)|аренд|посуточ|на долгий срок")
DEPOSIT = re.compile(r"взнос|залог|аванс|предоплат|задаток|рассрочк")
MONEY = re.compile(r"^(\d+(?:[.,]\d+|[ \u00a0]\d{3})*)\s*(тыс(?:яч\w*)?|миллион\w*|млн|[тkк])?\.?\s*(?:руб\w*|р|₽)?\.?$", re.I)


def value(text):
    m = MONEY.fullmatch(text.lower())
    if not m:
        return 0
    digits = re.sub(r"\s+", "", m[1])
    digits = re.sub(r"[.,](?=\d{3}(?:[.,]|$))", "", digits).replace(",", ".")
    if not re.fullmatch(r"\d+(?:\.\d+)?", digits):
        return 0
    unit = m[2] or ""
    return float(digits) * (1e6 if unit.startswith("м") else 1e3 if unit else 1)


def relative(old, other):
    x, y = value(old), value(other)
    if not x or not y:
        return 0
    # Short forms such as 62 after 60 000. Do not compare unrelated orders of magnitude.
    return next((ratio for factor in (1, 1000, .001, 1e6, 1e-6)
                 if 1.0001 < (ratio := factor*y/x) <= 2), 0)


def reasons(left, right, buyer, seller, price):
    result = set()
    if (re.search(r"(?:перв\w*|начальн\w*|первоначальн\w*)\s+взнос\w*\s*(?:в размере|от)?$|(?:залог|аванс|предоплата|задаток)\s*$", left)
            or re.match(r"^(?:залог|аванс|предоплат|задаток|первый взнос)", right)
            or (DEPOSIT.search(buyer) and re.match(r"^(?:могу )?(?:дать |внести |отдать )?сразу\b", right))):
        result.add("installment")
    if re.search(r"\bне хватает(?: еще| всего| только| буквально| примерно)?$", left):
        result.add("shortfall")
    if re.search(r"\b(?:скидк\w* (?:в|на)|сбро(?:сите|шу) на|подвин\w* на|скин\w* на)$", left) or (
            re.match(r"^(?:скину|скинете|скидк\w*|сброшу)\b", right) and not re.search(r"\bдо$",left)):
        result.add("discount")
    if EXCHANGE.search(buyer+" "+seller) and (
            re.search(r"(?:допла[тч]\w*|добавлю|накину|сверху)(?: (?:руб\w*|еще|примерно))?(?: \d+\s*[-–])?$", left)
            or re.match(r"^(?:могу |готов )?(?:допла[тч]|добав|накину|сверху)",right)):
        result.add("exchange")
    if re.search(r"\b(?:наш[её]л|нашла|нашли|предлагают|предложили|видел[аи]?|у других|у конкурентов|удачи)(?: мне)?(?: за| по)?$",left):
        result.add("reported")
    if re.search(r"не (?:потян\w*|могу отдать|могу заплатить|по карману)$|(?:это |очень )?дорого(?:вато)?(?: за)?$",left) or (
            re.match(r"^(?:(?:я|мы|мне|это|уже|слишком) )*(?:не осил|не потян|дороговато|дорого\b|много\b|выходит за рамки)",right)
            and not re.search(r"\?|но (?:давайте|готов|беру|соглас)",right)):
        result.add("negative")
    if (re.match(r"^(?:за что|за (?:оба|обе|все) или|актуальн\w*|это (?:за|с учетом|вместе))\b", right)
            or re.search(r"(?:что (?:я )?получ\w* за|какие варианты за|я так понимаю за)$",left)
            or (price in seller and re.match(r"^(?:это )?край(?: будет)?\s*\?",right))):
        result.add("price_query")
    if (re.search(r"(?:размер|площадь|пробег|модель|полупояс|длина|ширина|рост|вес|номер|форма|справка)\s*[№:]?$",left)
            or (re.search(r"\bесли$",left) and re.match(r"^(?:возьму|куплю|заберу).{0,14}скид",right))
            or (price.isdigit() and unit_reason(price+" "+right,0,len(price)))
            or (re.search(r"за \d+(?:[.,]\d+)?[кт]? (?:отдадите|продадите|уступите)$", left)
                and price.isdigit() and len(price) >= 3)):
        result.add("units")
    return result


def direct(left, right):
    if re.match(r"^(предлага(?:ли|ют|ет)|предложили|раньше|когда-то|у других)",right):
        return False
    if re.search(r"(?:дорого|не смогу|не готов|не буду|не куплю|уже купил|покупал|предлагали|доплач|нашел).{0,14}$",left):
        return False
    return bool(re.match(r"^(?:(?:руб\w*|р|₽|тыс\w*)\.?\s*)?(?:(?:я |могу |готов |сегодня |завтра |сейчас |приеду |подъеду |вам ){0,4})(?:забер[уе]|забрать|возьму|куплю|отдад|отдашь|уступите|продад|сможем|предлож|предлаг|договорим|торг возможен|и по рукам|отправите|рассмотр|край\b|максимум\b|предел\b)", right)
                or re.search(r"\b(?:могу предложить|предлаг\w*|предложу|готов[аы]? (?:взять|забрать|купить)|куплю|заберу|возьму|мой бюджет|на карте|на руках|мой максимум|давайте|может(?: хоть)?|потолок|край)(?: за| до)?$",left)
                or (re.search(r"(?:^| )за$",left) and re.fullmatch(r"\?+[).!]*",right)))


def parts_at(msg, start, end):
    return normalize(msg[:start]), normalize(msg[end:]).lstrip(", ")


def flags(row, old, buyer, seller):
    all_flags = []
    pattern = re.compile(r"(?<!\d)"+re.escape(old)+r"(?!\d)")
    for side, msg in row.messages:
        if side:
            continue
        hits = list(pattern.finditer(msg))
        if not hits:
            continue
        line = normalize(msg)
        nums = list(re.finditer(r"(?m)^\s*(\d{1,2})[.)]\s+(?=[а-яё])",msg.lower()))
        sequence = {h.span(1) for h in nums} if len(nums)>=3 and [int(h[1]) for h in nums]==sorted({int(h[1]) for h in nums}) else set()
        for hit in hits:
            reason = reasons(*parts_at(msg,*hit.span()),buyer,seller,normalize(old))
            if hit.span() in sequence or (old=="1" and "вот подробности" in line
                    and re.search(r"бюджет[^:]{0,16}от: 1 бюджет[^:]{0,16}до: 1\b",line)):
                reason.add("form")
            all_flags.append(reason)
    return set.intersection(*all_flags) if all_flags else set()


def boundaries(row, old, pool):
    out = {}
    c = next((c for c in pool if c.text==old),None)
    if c:
        msg = row.messages[c.message][1]
        after = msg[c.end:]
        for name in ("prefix","suffix"):
            new = edit(row,c,pool,name).text
            if new!=old:
                out[name] = new
        if after.startswith(".") and COMPOUND.search(old):
            out["compound_dot"] = old+"."
            if re.search(r"(?:т|тыс)\.\s*р$",old,re.I) and not any(
                    not s and old in text and old+"." not in text for s,text in row.messages):
                out["thousand_dot"] = old+"."
        if re.search(r"(?:\d\s*р|руб|₽)\.$",old,re.I) and not COMPOUND.search(old[:-1]):
            out["simple_dot"] = old[:-1]
        if re.fullmatch(r"\d+(?:[.,]\d+)?\s+[ктр]", old,re.I) and after[:1].isalpha():
            out["split_word"] = old[:-1].rstrip()
    if re.fullmatch(r"[а-яё ]+", old, re.I):
        extended = next((x.text for x in pool if x.text.startswith(old)
                         and re.fullmatch(r"\s+руб\w*", x.text[len(old):],re.I)), None)
        if extended:
            out["words_currency"] = extended
    if len(old)>12 and re.search(r"\b[а-яё]{3,}\b",old,re.I) and len(NUM.findall(old))>1:
        top = pool[0].text
        if PRICE.fullmatch(top) and old.startswith(top) and (old.endswith(top) or any(
                not s and top in m and old not in m for s,m in row.messages)):
            out["clipped"] = top
    return out


def restore_none(row, top, buyer, seller, left, right, resale):
    out = {}
    x = top.text
    if not value(x):
        return out
    previous = next((normalize(m) for side,m in reversed(row.messages[:top.message]) if side),"")
    if (re.search(r"\b(?:до|не более|не больше|максимум|потолок|в пределах|бюджет|лимит|на руках|рассчитыва\w* на)$",left)
            and (BUDGET.search(previous+" "+left) or re.search(r"(?:искать|ищу|хочу|можно|возможно|сделать|готов\w*|выйти|выходил\w*)",left)
                 or buyer.count("до "+normalize(x))>=2)):
        out["ceiling"] = x
        if (not re.search(r"\b(?:час\w*|дн\w*|метр\w*|год\w*|месяц\w*|пробег\w*|срок\w*|площад\w*)\b",left[-32:])
                and not re.match(r"^(?:числа|года|лет|км|час\w*|дня|месяц\w*)\b",right)
                and not re.search(r"в зависимости|подкорректир|отложить|обойтись|в рассрочку",left+" "+right)):
            out["money_limit"] = x
    if (re.search(r"\b(?:от )?\d+(?:[.,]\d+)?\s*(?:[-–—]|до)$",left)
            and (BUDGET.search(left) or re.search(r"интересн|а есть|нуж|ищу|готов|за |от \d|предлаг",left)
                 or direct(left,right))):
        out["range"] = x
    if re.search(r"^(?:дорог\w*|много\w*)[, ]+но (?:давайте|готов|беру|соглас)",right):
        out["accept"] = x
    if row.vertical=="Realty" and RENT.search(buyer) and not DEPOSIT.search(buyer) and (
            re.match(r"^(?:[+]|со всеми|с учетом|включая|устраивает|меня устраивает)",right)
            or re.search(r"за$|(?:по|за) месяц$|(?:суток|дней|месяц\w*) по$",left)):
        out["rent"] = x
    if row.vertical == "Realty" and RENT.search(buyer) and not DEPOSIT.search(buyer):
        context = left[-85:]+" "+right[:55]
        if (re.search(r"(?:готов\w*|соглас\w*|смогу|могу|можно|хочу|хотел\w*) (?:б[ыи] )?(?:сн(?:ять|имать)|платить|арендовать)"
                      r"|договори(?:ться|мся)|(?:нам|меня|нас) устроит|(?:сниму|арендую|сдадите)\b",context)
                and re.search(r"\b(?:по|за|до|ежемесячно|платить)$",left)
                and not re.search(r"комисси|задат|аванс|доплат|залог|не (?:готов|смогу|могу)",context)):
            out["rent_intent"] = x
    if direct(left,right) and (not resale or row.vertical!="Services"):
        out["offer"] = x
    if (resale and re.search(r"сколько|цена|сумм|почем",previous)
            and not left and not right.strip(" .!?") and not EXCHANGE.search(buyer)):
        out["sale_reply"] = x
    return out


def propose(row, old, pool):
    """Propose each change independently relative to the same frozen prediction."""
    if not pool:
        return {}
    buyer = " | ".join(normalize(m) for s,m in row.messages if not s)
    seller = " | ".join(normalize(m) for s,m in row.messages if s)
    resale = bool(SALE.search(buyer+" "+seller))
    top = pool[0]
    if old==NONE:
        msg = row.messages[top.message][1]
        l, r = parts_at(msg,top.start,top.end)
        if (unit_reason(msg.lower(),top.start,top.end) or reasons(l,r,buyer,seller,normalize(top.text))
                or EXCHANGE.search(l[-35:]) or re.match(r"^[.,]\d",r)):
            return {}
        return restore_none(row,top,buyer,seller,l,r,resale)
    out = boundaries(row,old,pool)
    veto = flags(row,old,buyer,seller)
    out.update({k:NONE for k in veto})
    if not value(old):
        return out
    pos = next((c.message for c in pool if c.text==old),None)
    if pos is None:
        return out
    best = {}
    def offer(key, text, ratio):
        if key not in best or ratio>best[key][0] or (ratio==best[key][0] and len(text)>len(best[key][1])):
            best[key] = (ratio,text)
    for c in pool:
        if c.text==old or not value(c.text):
            continue
        msg = row.messages[c.message][1]
        if (c.start and msg[c.start-1].isdigit()) or msg[c.end:c.end+1].isdigit():
            continue
        if re.match(r"^[.,]\d",msg[c.end:]) or re.search(r"\d[.,]$",msg[:c.start]):
            continue
        ratio = relative(old,c.text)
        if ratio:
            offer("maximum",c.text,ratio)
        left,right = parts_at(msg,c.start,c.end)
        if reasons(left,right,buyer,seller,normalize(c.text)) or unit_reason(msg.lower(),c.start,c.end):
            continue
        explicit = direct(left,right)
        if veto and (explicit or re.search(r"\b(?:бюджет|до|не более)$",left)):
            offer("restore",c.text,c.score)
        if not ratio or EXCHANGE.search(left[-35:]):
            continue
        if resale or (row.vertical=="Services" and re.match(r"^(?:продам|отдам)\b",right)):
            if (re.match(r"^(?:отдам|продам|готов отдать)\b",right)
                    or re.search(r"(?:желаемая|хочу|моя цена|отдам за|продам за)$",left)):
                offer("resale",c.text,ratio)
        elif explicit and c.message != pos:
            offer("later" if c.message > pos else "earlier",c.text,ratio)
    out.update({k:t for k,(_,t) in best.items()})
    return out
