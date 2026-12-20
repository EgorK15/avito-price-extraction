"""Decisions after ranking. Contains no submission-specific data or identifiers."""
from price.service_context import proposal
from .realty import inspect, LEVEL

SERVICES = frozenset({"document_number", "cannot_afford", "price_reaction", "past_spend", "acceptable"})


def correction(row, answer, pool):
    if row.vertical == "Services":
        change = proposal(row, answer, pool)
        if change and change.reason in SERVICES:
            return change
    if row.vertical == "Realty":
        change = inspect(row, answer, pool)
        if change and LEVEL[change.reason] in {"A", "B"}:
            return change
    return None


def apply(rows, answers, pools):
    result = answers.copy()
    for r in rows:
        change = correction(r, answers[r.id], pools[r.id])
        if change:
            result[r.id] = change.price
    return result
