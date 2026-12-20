import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from price.data import Chat, NONE
from price.meaning import mention
from price.metrics import Candidate
from price.service_intent import TASKS
from price.spans import MARKERS
from pipeline.ensemble import Panel
from pipeline import service_neural_eval as evaluation
from pipeline.service_experiment import FIXED, predict
from pipeline.service_neural_eval import combine, decision_scores, direct, direct_errors, probability
from pipeline.service_transformer import CLASSES, expand, forward, key, numbers, windows
from pipeline.service_warmup import initializer


class ToyTokenizer:
    def get_vocab_size(self, with_added_tokens):
        return 300

    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=[ord(c) % 250 + 3 for c in text])


def distribution(labels, positive):
    return [float(k == positive) for k in labels]


class TransformerRoles(unittest.TestCase):
    def test_long_chat_has_one_owner_for_every_position(self):
        chat = Chat("c", "Services", ((True, " ".join(["сколько за 10 шт?"] * 15)),
                                     (False, "Уложимся в 10 000? <PHONE-#33>"),
                                     (True, "Нужно пятнадцать тысяч")))
        spans = list(numbers(chat))
        chunks = windows(chat, ToyTokenizer(), 48)
        self.assertGreater(len(chunks), 2)
        self.assertEqual([k for w in chunks for k in w.anchors.values()], [key(chat, m) for m in spans])
        for w in chunks:
            self.assertLessEqual(len(w.ids), 48)
            for i, (_, msg, a, b) in w.anchors.items():
                side, text = chat.messages[msg]
                self.assertEqual(w.ids[i - 1], 300 + int(side))
                self.assertEqual(w.ids[i], 300 + len(MARKERS))
                self.assertNotEqual(text[a:b], "33")
        self.assertEqual(chunks, windows(replace(chat, target="10 000"), ToyTokenizer(), 48))

    def test_empty_and_too_long(self):
        chat = Chat("c", "Services", ((False, "Привет"),))
        self.assertFalse(windows(chat, ToyTokenizer()))
        with self.assertRaises(ValueError):
            windows(replace(chat, messages=((False, "9" * 50),)), ToyTokenizer(), 40)

    def test_head_expansion_does_not_copy_old_non_price_to_provider(self):
        old = torch.nn.Linear(4, 8)
        with torch.no_grad():
            old.weight.fill_(1)
        fake = SimpleNamespace(classifier=SimpleNamespace(out_proj=old),
                               config=SimpleNamespace(label2id={k: i for i, k in enumerate("ABCDEFGH")}),
                               _init_weights=lambda layer: torch.nn.init.zeros_(layer.weight))
        expand(fake)
        self.assertEqual(fake.num_labels, 17)
        head = fake.classifier.out_proj
        self.assertEqual(head.weight[CLASSES.index("G")].sum().item(), 0.)
        self.assertEqual(head.weight[CLASSES.index("A")].sum().item(), 4.)

    def test_marker_classifier_forward_and_gradients(self):
        chat = Chat("c", "Services", ((True, "9 кг?"), (False, "8 за 400")))
        chunks = windows(chat, ToyTokenizer())
        layer = torch.nn.Embedding(310, 4)
        head = torch.nn.Linear(4, 17)
        fake = SimpleNamespace(roberta=lambda input_ids, attention_mask:
                               SimpleNamespace(last_hidden_state=layer(input_ids)),
                               classifier=lambda x: head(x[:, 0]))
        keys, values = forward(fake, chunks, torch.device("cpu"))
        self.assertEqual(list(keys), [key(chat, m) for m in numbers(chat)])
        self.assertEqual(values.shape, (3, 17))
        values.square().sum().backward()
        self.assertIsNotNone(layer.weight.grad)

    def test_out_of_fold_warmup(self):
        items = [SimpleNamespace(cid=k, key=k) for k in "aaabbc"]
        kept, y, meta = initializer({"a"}, 0, items, list("ABCDEF"))
        self.assertEqual([m.cid for m in kept], ["b", "b", "c"])
        self.assertEqual(y, ("D", "E", "F"))
        self.assertEqual(meta["n"], 3)

    def test_non_price_mapping_and_repetition(self):
        p = distribution("ABCDEFGH", "G"), distribution(CLASSES, "G")
        q = distribution("ABCDEFGH", "G"), distribution(CLASSES, "M")
        self.assertEqual(probability(p, "list_index", prior=True), 1.)
        self.assertEqual(probability(p, "list_index"), 0.)
        groups = {"x": {"list_index": (NONE, [{"span": (0, 0, 1)}, {"span": (1, 0, 1)}])}}
        scores = decision_scores(groups, {("x", 0, 0, 1): q, ("x", 1, 0, 1): p})
        self.assertEqual(predict({"x": "3"}, scores, FIXED)["x"], "3")

    def test_direct_and_consensus(self):
        chat = Chat("x", "Services", ((False, "8 штук за 44к"),))
        pool = [Candidate(value, 1., 0, chat.messages[0][1].index(value),
                          chat.messages[0][1].index(value) + len(value)) for value in ("8", "4", "44к")]
        data = {key(chat, m): (None, distribution(CLASSES, role))
                for m, role in zip(numbers(chat), "MA", strict=True)}
        self.assertEqual(direct(chat, pool, data), "44к")
        self.assertEqual(direct(chat, pool[:2], data), NONE)

        def scores(p):
            return {"x": {TASKS[1]: ("44к", p)}}

        modes = combine(scores(.9), scores(.3), scores(.8), scores(.9))
        self.assertEqual(predict({"x": NONE}, modes["majority"], FIXED)["x"], "44к")
        self.assertEqual(predict({"x": NONE}, modes["unanimous"], FIXED)["x"], NONE)
        modes = combine(scores(.9), scores(.7), scores(.8), scores(.1))
        self.assertEqual(predict({"x": NONE}, modes["unanimous"], FIXED)["x"], "44к")
        self.assertEqual(predict({"x": NONE}, modes["four"], FIXED)["x"], NONE)

    def test_direct_error_attribution(self):
        labels = ["12", "12к", "1", "3", "7", NONE]
        chats = [Chat(str(i), "Services", ((False, "1 час за 12к или 3 за 7"),), y)
                 for i, y in enumerate(labels)]
        pool = [Candidate(value, 1., 0, pos, pos + len(value))
                for value, pos in [("1", 0), ("12", 9), ("3", 17), ("7", 22)]]
        data = {key(r, m): (None, distribution(CLASSES, role)) for r in chats
                for m, role in zip(numbers(r), "MAAB", strict=True)}
        pools = {r.id: list(pool) for r in chats}
        pools["4"][-1] = Candidate("за 7", 1., 0, 19, 23)
        chats[4] = replace(chats[4], target="за 7")
        pred = {r.id: direct(r, pools[r.id], data) for r in chats}
        self.assertEqual(direct_errors(chats, pools, data, pred),
                         dict(hit=1, absent=1, ineligible=1, rejected=1, outranked=1, wrong_same_digits=1))

    def test_role_replacement_is_local_and_neutral_on_missing_alignment(self):
        rows = [Chat(k, v, ((False, "15 или сто"),)) for k, v in (("x", "Services"), ("y", "Realty"))]
        pool = [Candidate("15", 0., 0, 0, 2), Candidate("сто", 0., 0, 7, 10)]
        keys = [mention(rows[0], c).key for c in pool]
        data = {("x", 0, 0, 2): (None, distribution(CLASSES, "B"))}
        features = Panel(rows, {r.id: pool for r in rows}, None, None, None, None,
                         np.array([[-3., -3.], [2., 2.]]))
        outputs = []

        def capture(panel, x, held):
            self.assertTrue(held)
            outputs.append(panel.offsets.tolist())
            return dict.fromkeys(("x", "y"), NONE)

        class Inputs(dict):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        reader = Inputs(ids=np.array(["x", "y"]), scores=np.zeros((2, 2)))
        old = Inputs(keys=keys, prob=np.array([distribution("ABCDEFGH", "G")] * 2))
        with patch.object(evaluation, "panel", return_value=features), \
                patch.object(evaluation, "ambiguous", return_value=True), \
                patch.object(Panel, "predict", capture), \
                patch.object(np, "load", side_effect=[reader, old]):
            _, info = evaluation.inside_ensemble("cal", rows, data, {"x": NONE, "y": NONE})
        self.assertEqual(outputs, [[[-3, -3], [2, 2]], [[1, 1], [2, 2]], [[5, 1], [2, 2]]])
        self.assertEqual(info, dict(replaced=1, missing=1))
        self.assertEqual(evaluation.WEIGHTS[CLASSES.index("G")], -.75)
