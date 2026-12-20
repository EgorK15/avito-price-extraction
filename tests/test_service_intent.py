import unittest
from dataclasses import replace

from price.data import Chat, NONE
from price.metrics import Candidate
from price.service_intent import TASKS, candidates, contexts, decide, training
from pipeline.service_experiment import FIXED, options, tune


def chat(*messages):
    return Chat("local", "Services", tuple(messages))


def span(row, i, value):
    a = row.messages[i][1].index(value)
    return Candidate(value, 0., i, a, a + len(value))


class ServiceIntent(unittest.TestCase):
    def test_form_or_independent_offer(self):
        row = chat((False, "1) этаж\n2) метраж\n3) сроки"))
        self.assertIn("list_index", candidates(row, "2", [], narrow=True))
        again = replace(row, messages=row.messages + ((False, "Могу предложить 2"),))
        self.assertFalse(candidates(again, "2", []))
        budget = chat((False, "Адрес:\nцентр\nБюджет:\n3300\nСроки:\nзавтра"))
        self.assertIn("list_index", candidates(budget, "3300", []))
        self.assertFalse(candidates(budget, "3300", [], narrow=True))
        rates = chat((False, "5 рублей за штуку\n8 рублей с упаковкой"))
        self.assertFalse(candidates(rates, "8 рублей", [], narrow=True))

    def test_question_and_fee(self):
        row = chat((False, "Хочу сдать ноутбук на разбор"), (True, "Сколько просите?"),
                   (False, "18 500"), (True, "Дорого"))
        pool = [span(row, 2, "18 500")]
        self.assertEqual(candidates(row, NONE, pool, narrow=True)["price_reply"][0], "18 500")
        fee = replace(row, messages=(row.messages[0], (True, "Сколько за доставку?"), *row.messages[2:]))
        self.assertFalse(candidates(fee, NONE, pool, narrow=True))
        self.assertFalse(candidates(replace(row, vertical="Goods"), NONE, pool))

    def test_expectation(self):
        row = chat((False, "Рассчитываю примерно на 14,5к"))
        pool = [span(row, 0, "14,5к")]
        self.assertEqual(candidates(row, NONE, pool, narrow=True)["expected_budget"][0], "14,5к")
        self.assertFalse(candidates(row, "14,5к", pool))
        short = [span(row, 0, "14")]
        self.assertFalse(candidates(row, NONE, short))
        self.assertFalse(candidates(row, NONE, short * 5 + pool))
        time = chat((False, "Планирую на 14 дней"))
        self.assertFalse(candidates(time, NONE, [span(time, 0, "14")], narrow=True))

    def test_weak_labels_and_mask(self):
        row = chat((True, "Бюджет 77?"), (False, "<ID-#222> Бюджет до 71, хотелось бы 7"))
        self.assertEqual([x.number for x in contexts(row)], ["71", "7"])
        examples = training([replace(row, target="7")])
        self.assertEqual([y for _, _, y in examples["expected_budget"]], [0, 1])
        with self.assertRaises(ValueError):
            training([row])

    def test_inference_has_no_label_features(self):
        row = chat((False, "Думаю уложиться в 34к"))
        pool = [span(row, 0, "34к")]
        def trial(key, target):
            result = options([replace(row, id=key, target=target)], {key: NONE}, {key: pool})
            return [x[key] for x in result]
        self.assertEqual(trial("a", "34к"), trial("b", NONE))

    def test_conflict_and_thresholds(self):
        scores = {"price_reply": ("20", .54), "expected_budget": ("25", .9)}
        self.assertEqual(decide(NONE, scores, FIXED), NONE)
        self.assertEqual(decide(NONE, scores, FIXED, ("price_reply",)), "20")
        row = replace(chat((False, "20 или 25")), target="25")
        cuts = tune([row], {row.id: NONE}, {row.id: scores})
        self.assertEqual(set(cuts), set(TASKS))
        self.assertGreater(cuts["price_reply"], 1.)
        self.assertEqual(decide(NONE, scores, cuts), "25")
