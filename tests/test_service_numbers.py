import json
import unittest
from dataclasses import replace

import numpy as np

from price.data import Chat, NONE
from price.service_intent import TASKS, contexts, training
from pipeline.service_numbers import LABELS, ROLES, numbers, signature, decode
from pipeline.service_retrain import rich, semantic_examples, all_examples, role_heads, agreement


def chat(*messages, target=NONE):
    return Chat("a", "Services", tuple(messages), target)


class ServiceNumbers(unittest.TestCase):
    def test_published_labels_have_no_text_columns(self):
        labels = json.loads(LABELS.read_text(encoding="utf-8"))
        self.assertEqual(set(labels), {"order_sha256", "codes"})
        self.assertRegex(labels["order_sha256"], r"^[a-f0-9]{64}$")
        codes = "".join(labels["codes"])
        self.assertEqual(len(codes), 24347)
        self.assertEqual(set(codes), set(ROLES))

    def test_numeric_and_spelled_offsets(self):
        r = chat((True, "Есть <PHOTO-#49>. От 7 500 рублей."),
                 (False, "Уложимся в пять тысяч? За 6 тысяч точно не возьму."))
        ms = list(numbers(r))
        self.assertEqual([m.value for m in ms], ["7 500", "пять тысяч", "6"])
        self.assertEqual([m.seller for m in ms], [True, False, False])
        for m in ms:
            self.assertEqual(m.value, r.messages[m.message][1][m.start:m.end])

    def test_alignment_and_role_guard(self):
        r = chat((True, "Предлагаю 1500"), (False, "Давайте за 1600"))
        data = [(r, list(numbers(r)))]
        packed = dict(order_sha256=signature(data), codes=["G", "A"])
        self.assertEqual(list(decode(data, packed)[r.messages].values()), ["G", "A"])
        for bad in ("A", "AX", "AG", "GG", "GX"):
            with self.assertRaises(ValueError):
                decode(data, dict(packed, codes=[bad]))
        other = replace(r, messages=tuple(reversed(r.messages)))
        with self.assertRaises(ValueError):
            decode([(other, list(numbers(other)))], packed)
        with self.assertRaises(ValueError):
            decode([(r, list(reversed(list(numbers(r)))))], packed)

    def test_two_valid_bids(self):
        r = chat((False, "Бюджет 12к"), (True, "Мало"), (False, "Могу уложиться в 14к"), target="14к")
        data = [(r, list(numbers(r)))]
        index = decode(data, dict(order_sha256=signature(data), codes=["BB"]))
        weak = training([r])["expected_budget"]
        role = semantic_examples([r], index, contexts)["expected_budget"]
        self.assertEqual([y for _, _, y in weak], [0, 1])
        self.assertEqual([y for _, _, y in role], [1, 1])
        self.assertEqual(semantic_examples([replace(r, target=None)], index, contexts)["expected_budget"], role)

    def test_full_training_scope_and_inference(self):
        r = chat((True, "Какая температура нагрева?"), (False, "Максимум 85"),
                 (True, "Стоимость три тысячи"))
        data = [(r, list(numbers(r)))]
        index = decode(data, dict(order_sha256=signature(data), codes=["TG"]))
        examples = all_examples([r], index)
        self.assertEqual([y for _, _, y in examples], ["T", "G"])
        self.assertEqual([f["seller"] for _, f, _ in examples], [False, True])
        self.assertEqual(len(list(rich(r))), 1)
        self.assertTrue(list(rich(r))[0].features["technical_limit"])
        self.assertFalse(list(rich(replace(r, messages=((True, "Какой бюджет?"), *r.messages[1:]))))[0]
                         .features["technical_limit"])
        self.assertEqual(list(rich(r)), list(rich(replace(r, id="", target="85"))))

    def test_probability_aggregation(self):
        class Model:
            classes_ = list("AGBMT")

            @staticmethod
            def predict_proba(x):
                return np.array([[.25, .1, .35, .1, .2] for _ in x])
        heads = role_heads(Model())
        self.assertEqual(set(heads), set(TASKS))
        self.assertAlmostEqual(heads["list_index"].predict_proba([{}])[0, 1], .3)
        for t in ("price_reply", "expected_budget"):
            self.assertAlmostEqual(heads[t].predict_proba([{}])[0, 1], .6)

    def test_agreement_needs_same_task_and_value(self):
        a = {"a": {"price_reply": ("10", .9), "expected_budget": ("20", .7)},
             "b": {"list_index": (NONE, .6)}}
        b = {"a": {"price_reply": ("20", .9), "expected_budget": ("20", .4)}, "b": {}}
        self.assertEqual(agreement(a, b), {"a": {"expected_budget": ("20", .4)}, "b": {}})
