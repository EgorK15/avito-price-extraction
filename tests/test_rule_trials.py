import unittest

from price.data import Chat, NONE
from price.metrics import Candidate
from price.rule_trials import propose, relative
from pipeline.evaluate_rules import merge
from pipeline.finalize import combine


def proposals(messages, old, options, vertical="Goods"):
    row = Chat("unused", vertical, tuple(messages))
    choices = []
    for i, text in options:
        pos = row.messages[i][1].index(text)
        choices.append(Candidate(text, 1, i, pos, pos+len(text)))
    return propose(row, old, choices)


class RuleTrials(unittest.TestCase):
    def test_raise(self):
        for first, last in [("21к", "22 500"), ("620 000", "650"), ("32", "33к")]:
            rows = [(False, f"За {first} отдадите?"), (True,"Мало"),
                    (False, f"Давайте за {last}, заберу")]
            self.assertGreater(relative(first, last), 1)
            self.assertEqual(proposals(rows, first, [(0,first), (2,last)])["later"], last)

    def test_non_offers(self):
        for other in ("рассчитываю на 33 месяца", "мне за 33 предлагали",
                      "уже купил за 33", "за 33 не готов"):
            rows = [(False, "За 30 готов взять"), (False, other)]
            self.assertNotIn("later", proposals(rows,"30",[(0,"30"),(1,"33")]))

    def test_rent(self):
        for sentence in ("Готов арендовать за 23500", "За 23500 можно снимать?",
                         "Хочу снять на полгода, готов платить 23500"):
            changes = proposals([(False, sentence)], NONE, [(0,"23500")], "Realty")
            self.assertEqual(changes["rent_intent"], "23500")
        for sentence in ("Готов арендовать, залог за 23500", "Сдаете квартиру за 23500?"):
            changes = proposals([(False,sentence)], NONE, [(0,"23500")], "Realty")
            self.assertNotIn("rent_intent", changes)

    def test_boundaries(self):
        result = proposals([(False,"Готов дать 4,25 млн. руб., наличными")],
                           "4,25 млн. руб",[(0,"4,25 млн. руб")])
        self.assertEqual(result["compound_dot"], "4,25 млн. руб.")
        self.assertNotIn("compound_dot",proposals([(False,"Возьму за 7 тыс. р")],
                                                   "7 тыс. р",[(0,"7 тыс. р")]))

    def test_conflicts_abstain(self):
        rules = ("one", "two")
        self.assertEqual(merge({"a":{"one":"20","two":"25"}}, rules), {})
        self.assertEqual(merge({"a":{"one":"20","two":"20"}}, rules), {"a":"20"})

    def test_final_combination(self):
        baseline = dict(a="5", b=NONE, c="14", d="10", e=NONE)
        checks = dict(a="6", c="15", d="11")
        context = dict(baseline, b="9", c="16", d="11")
        self.assertEqual(combine(baseline, checks, context),
                         dict(a="6", b="9", c="14", d="11", e=NONE))
        with self.assertRaises(ValueError):
            combine(baseline, dict(f="4"), context)
