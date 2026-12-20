"""Classify numeric mentions in forms, resale replies and expected budgets."""
from dataclasses import dataclass
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .cleanup import SUFFIX
from .data import NONE
from .filters import unit_reason
from .meaning import MASK, NUM
from .service_context import PRICE, normalize

TASKS = ("list_index", "price_reply", "expected_budget")
FIELDS = re.compile(r"(?m)^[^\n:]{1,70}:[ \t]*\r?$")
ITEM = re.compile(r"(?m)^[ \t]*(\d{1,2})(?:[.)\]:-]|[ \t])[ \t]*(?=[а-яёa-z])", re.I)
EXPECT = re.compile(
    r"\b(?:думал\w*|думаю|ожида\w*|рассчитыв\w*|надея\w*|планир\w*|предполаг\w*|"
    r"хотел\w*|считал\w*|ориентир\w*|бюджет\w*|лимит\w*|потолок|максим\w*|"
    r"уложи\w*|примерно|около|где[ -]то|в пределах|в райо?не|до|не более|не больше)\b")
INTENT = re.compile(r"\b(?:думал\w*|думаю|ожида\w*|рассчитыв\w*|надея\w*|планир\w*|предполаг\w*|хотел\w*|считал\w*|ориентир\w*)\b")
LIMIT = re.compile(r"бюджет|потолок|лимит|уложи|на руках|не больше|не более|максим")
APPROX = re.compile(r"в райо?не|около|примерно|ориентировочно|в пределах|где[ -]то")
SALE = re.compile(r"\b(?:прода\w*|скуп\w*|выкуп\w*|купите|покупаете|заберете|возьмете|сдать|отдам|на разбор)\b")
ASK = re.compile(r"сколько|цен[ауые]|ценник|стоимость|просите|какую сумму|почем|деньгам|хотите|хотели|рассчитыва|бюджет|предлагаете|отдадите")
PRICE_ASK = re.compile(r"\b(?:цен[аеыу]|ценник|почем|за сколько|сколько (?:за|хотите|просите)|по деньгам|какую сумму|сколько стоят|стоимость|бюджет)\b")
RESPONSE = re.compile(r"дорог|много|дешев|стоим|торг|предлож|сниз|цен|выгод|рубл|не интерес|не подходит|максимум|соглас")
NONCASH = re.compile(r"вес|размер|высот|длин|метр|площад|возраст|сколько лет|сколько (?:человек|штук|детей|гостей)|год[ау]? выпуска|время|когда|пробег|номер|цвет|модель")
SIDE = re.compile(r"штраф|долг|залог|доплат|комисси|доставк|аванс|предоплат|скидк|взнос|обмен|бартер")
UNWILLING = re.compile(r"дорого|не могу|не получится|не потян|не готов|не осил|отказ|не подходит")
HISTORY = re.compile(r"купил|продал|заплатил|отдал|потратил|нашел|нашла|предлагали|другие|брали|год назад")
CASH = re.compile(r"руб|₽|тыс|деньг|цена|стоим|платить|сумм|денег|дешев|дорого|прайс|налич")
FUTURE = re.compile(r"\b(?:будет|выйдет|вышло|получится|обойдется|стоит|стоят|уложиться|встанет)\b")
ACTION = re.compile(r"готов|заберу|возьму|куплю|предлагаю|заплачу|договорим|устроит|можно|соглас")
TOKEN = re.compile("[а-яё]{3,}")


@dataclass(frozen=True)
class Context:
    message: int
    start: int
    end: int
    number: str
    groups: tuple
    features: dict


def contexts(row, *, mentions=None):
    """Use only the original dialogue. Keep offsets even around masked values."""
    messages = [normalize(m) for _, m in row.messages]
    buyer = " ".join(m for m, (side, _) in zip(messages, row.messages) if not side)
    seller = " ".join(m for m, (side, _) in zip(messages, row.messages) if side)
    for i, (side, raw) in enumerate(row.messages):
        if side and mentions is None:
            continue
        source = MASK.sub(lambda m: " " * len(m[0]), raw)
        numbers = ([m.span() for m in NUM.finditer(source)] if mentions is None
                   else [(m.start, m.end) for m in mentions if m.message == i])
        if not numbers:
            continue
        prev = next((j for j in range(i - 1, -1, -1) if messages[j]), None)
        nxt = next((j for j in range(i + 1, len(messages)) if messages[j]), None)
        q = messages[prev] if prev is not None and row.messages[prev][0] else ""
        reply = messages[nxt] if nxt is not None and row.messages[nxt][0] else ""
        items = list(ITEM.finditer(source))
        indices = [int(x[1]) for x in items]
        labels = len(FIELDS.findall(source))
        survey = labels >= 2 or source.count("·") >= 3
        listed = len(items) >= 2
        for a, b in numbers:
            number = source[a:b]
            suffix = SUFFIX.match(source[b:])
            end = b + (suffix.end() if suffix else 0)
            left, right = normalize(source[:a])[-90:], normalize(source[end:])[:65]
            line_left = source[:a].split("\n")[-1].strip()
            after = source[end:].split("\n")[0].strip()
            single = not (left.strip(" .!?") or right.strip(" .!?"))
            groups = []
            if survey or listed:
                groups.append("list_index")
            if q and len(left) + len(right) <= 42 and (ASK.search(q) or SALE.search(buyer + " " + seller)):
                groups.append("price_reply")
            if EXPECT.search(left[-64:]) or LIMIT.search(right[:32]) or APPROX.search(right[:25]):
                groups.append("expected_budget")
            if not groups and mentions is None:
                continue
            caption = normalize(source[:a].rstrip().split("\n")[-1]) if source[:a].strip() else ""
            f = {
                "list_item": any(x.span(1) == (a, b) for x in items),
                "ordered": listed and indices == sorted(set(indices)),
                "form": survey, "field": not line_left and not after,
                "price_field": bool(re.search(r"(?:бюджет\w*|цен[ауые]|стоимость|сумм[ауые])[^:.\d]{0,20}:?$", caption)),
                "line_start": not line_left, "punctuated": bool(re.match(r"^[.)\-:]", after)),
                "single": single, "short": len(left) + len(right) < 12,
                "explicit_unit": bool(suffix), "fractional": bool(re.search(r"[.,]", number)),
                "small": len(number) <= 2, "digits": min(len(re.sub(r"\D", "", number)), 6) / 6,
                "one": len(numbers) == 1, "many": len(numbers) > 3,
                "unit": bool(unit_reason(source.lower(), a, b)), "asks": "?" in messages[i],
                "question": bool(q), "money_question": bool(PRICE_ASK.search(q)),
                "measurement": bool(NONCASH.search(q[-90:])), "fee_question": bool(SIDE.search(q[-90:])),
                "object": bool(NONCASH.search(left[-35:] + " " + right[:15])),
                "reply": bool(reply), "response_money": bool(RESPONSE.search(reply)),
                "response_number": bool(NUM.search(reply)), "response_decline": bool(UNWILLING.search(reply)),
                "sale_buyer": bool(SALE.search(buyer)), "sale_seller": bool(SALE.search(seller)),
                "sale_ask": bool(SALE.search(q)), "asked_amount": bool(ASK.search(q)),
                "money_topic": bool(CASH.search(q + " " + reply)), "money": bool(CASH.search(left + " " + right)),
                "intent": bool(INTENT.search(left[-64:])), "bound": bool(LIMIT.search(left[-50:] + " " + right[:32])),
                "estimate": bool(APPROX.search(left[-50:] + " " + right[:25])),
                "expect_cost": bool(FUTURE.search(left[-30:] + " " + right[:25])),
                "offer": bool(ACTION.search(left + " " + right)), "side": bool(SIDE.search(left + " " + right)),
                "other": bool(HISTORY.search(left + " " + right)), "reject": bool(UNWILLING.search(left + " " + right)),
                "at_most": bool(re.search(r"\bдо$", left)),
                "price_link": bool(re.search(r"\b(?:за|по|до|на|около)$", left)),
                "time": bool(re.match(r"^(?:числа|го |дней|недел|месяц|год|лет|час|минут)", right)),
            }
            f.update(dialogue=f["single"] and f["money_question"] and f["response_money"],
                     requested=f["sale_buyer"] and f["money_question"],
                     expected=f["intent"] and (f["estimate"] or f["expect_cost"]),
                     ordinal=f["ordered"] and f["list_item"])
            # No literal price, chat ID or learned absolute offsets in the vocabulary.
            for prefix, text in (("l", left[-40:]), ("r", right[:30]), ("q", q[-50:]), ("a", reply[:40])):
                for word in TOKEN.findall(text):
                    f[prefix + "_" + word[:5]] = .35
            yield Context(i, a, b, number, tuple(groups), f)


def training(rows, *, extract=contexts):
    """Weak supervision from the winning span, not an annotation of every mention."""
    examples = {name: [] for name in TASKS}
    for r in rows:
        if r.target is None:
            raise ValueError("Missing supervision")
        for ctx in extract(r):
            line = r.messages[ctx.message][1]
            inside = r.positive and any(m.start() <= ctx.start and ctx.end <= m.end()
                                        for m in re.finditer(re.escape(r.target), line))
            features = ctx.features if r.vertical == "Services" else dict(ctx.features, source=r.vertical)
            for task in ctx.groups:
                y = not inside if task == "list_index" else inside
                examples[task].append((r.id, features, int(y)))
    return examples


def fit_models(examples, allowed):
    models = {}
    for task in TASKS:
        pairs = [(f, y) for key, f, y in examples[task] if key in allowed]
        x, y = zip(*pairs)
        if len(set(y)) != 2:
            raise ValueError(f"Only one class for {task}")
        model = make_pipeline(DictVectorizer(), LogisticRegression(C=1., max_iter=500, solver="liblinear",
                                                                  random_state=72))
        models[task] = model.fit(list(x), y)
    return models


def relevant(task, f):
    """Optional narrower scope, independent of the learned classifier score."""
    if task == "list_index":
        return not f["explicit_unit"] and (f["list_item"] or not (f["price_field"] or f["offer"]))
    if f["unit"] or f["time"] or f["side"]:
        return False
    if task == "price_reply":
        return (not f["measurement"] and not f["fee_question"] and f["asked_amount"]
                and (f["sale_buyer"] or f["sale_seller"] or f["dialogue"]))
    if task == "expected_budget":
        return f["bound"] or f["intent"] or (f["estimate"] and f["expect_cost"])
    raise ValueError(task)


def candidates(row, old, pool, *, narrow=False, spans=None):
    """All occurrences must support a deletion. A restoration must be in the original five."""
    if row.vertical != "Services":
        return {}
    if spans is None:
        spans = list(contexts(row))
    if old != NONE:
        if not PRICE.fullmatch(old):
            return {}
        hits = [(i, m.start(), m.end()) for i, (side, msg) in enumerate(row.messages) if not side
                for m in re.finditer(r"(?<!\d)" + re.escape(old) + r"(?!\d)", msg)]
        matched = [ctx for ctx in spans if "list_index" in ctx.groups
                   and any(ctx.message == i and ctx.start == a and ctx.end <= b for i, a, b in hits)]
        if (matched and len(matched) == len(hits)
                and (not narrow or all(relevant("list_index", c.features) for c in matched))):
            return {"list_index":(NONE, [c.features for c in matched])}
        return {}
    result = {}
    for cand in pool[:5]:
        if not PRICE.fullmatch(cand.text):
            continue
        side, raw = row.messages[cand.message]
        if side or raw[cand.start:cand.end] != cand.text:
            raise ValueError("Invalid source candidate")
        for ctx in spans:
            if ctx.message != cand.message or ctx.start != cand.start or ctx.end > cand.end:
                continue
            for task in ctx.groups:
                if task != "list_index" and (not narrow or relevant(task, ctx.features)):
                    result.setdefault(task, (cand.text, [ctx.features]))
    return result


def estimate(models, options):
    results = {key:{} for key in options}
    for task in TASKS:
        entries = [(key, price, vectors) for key, group in options.items()
                   for name, (price, vectors) in group.items() if name == task]
        if not entries:
            continue
        x = [v for _, _, vectors in entries for v in vectors]
        probabilities = models[task].predict_proba(x)[:, 1]
        offset = 0
        for key, price, vectors in entries:
            stop = offset + len(vectors)
            results[key][task] = (price, float(np.min(probabilities[offset:stop])))
            offset = stop
    return results


def decide(old, scores, thresholds, tasks=TASKS):
    values = {value for task, (value, p) in scores.items() if task in tasks and p >= thresholds[task]}
    return values.pop() if len(values) == 1 else old
