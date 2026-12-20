import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from price.data import Chat, NONE, VERTICALS, check_submission, split_train, write_submission
from price.metrics import Candidate, calibrate, decide, evaluate
from price.reader import band_scores, decode, marginal_loss
from price.spans import Format, encode, value_at


class Characters:
    """No downloads needed for offset and scoring tests."""
    def token_to_id(self, token):
        return {"<s>": 1, "</s>": 2}[token]

    def get_vocab_size(self, with_added_tokens=False):
        return 50

    def encode(self, text, add_special_tokens=False):
        offsets = [(i, i+1) for i in range(len(text))]
        return SimpleNamespace(ids=[5]*len(text), offsets=offsets)


def example(text, target, *, fmt=Format(), seller="Цена 1000"):
    chat = Chat("007", "Goods", ((True, seller), (False, text)), target)
    return encode(chat, Characters(), fmt, supervise=True)


class TestReader(unittest.TestCase):
    def test_exact_slice_and_repeat(self):
        ex = example("За 12,5к? Дам 12,5к.", "12,5к", seller="12,5к")
        w, = ex.windows
        self.assertEqual(len(w.gold), 2)
        for i, j in w.gold:
            self.assertEqual(w.positions[i][0], 1)
            self.assertEqual(value_at(ex.chat, w, i, j), "12,5к")
        amount = "10 000 ₽"
        ex = example(amount, amount)
        w, = ex.windows
        self.assertEqual(value_at(ex.chat, w, *w.gold[0]), amount)
        self.assertTrue(example("могу дать пять тысяч", "пять тысяч").windows[0].gold)

    def test_cannot_use_seller_metadata_or_partial_number(self):
        for text, target in [("Дорого", "1000"), ("15000", "500"),
                             ("см. <PHONE-#0>", "0"), ("Ок " + r"\uD83D", "83")]:
            ex = example(text, target)
            self.assertFalse(any(w.gold for w in ex.windows))

    def test_unknown_labels_do_not_change_inference(self):
        chat = Chat("007", "Goods", ((False, "за 12?"),), "12")
        unlabelled = Chat(chat.id, chat.vertical, chat.messages)
        self.assertEqual(encode(chat, Characters(), Format()).windows,
                         encode(unlabelled, Characters(), Format()).windows)

    def test_all_window_boundaries(self):
        fmt = Format(length=36, overlap=12, width=8)
        for offset in range(70):
            ex = example("а"*offset+"500 руб"+"б"*50, "500 руб", fmt=fmt)
            self.assertEqual(sum(len(w.gold) for w in ex.windows), 1)
            for w in ex.windows:
                self.assertLessEqual(len(w.ids), fmt.length)
                self.assertEqual(len(w.starts), len(w.ids))
                for i, j in w.gold:
                    self.assertEqual(value_at(ex.chat, w, i, j), "500 руб")

    def test_no_cross_message_span(self):
        r = Chat("12", "Transport", ((False, "10"), (False, "тысяч")))
        w, = encode(r, Characters(), Format()).windows
        x = torch.zeros((1, len(w.ids)))
        s = band_scores(x, x, torch.tensor([w.starts]), torch.tensor([w.ends]), 24)
        first = w.positions.index((0, 0, 1))
        last = w.positions.index((1, 4, 5))
        self.assertLess(s[0, first, last-first].item(), -1000)
        self.assertEqual(s[0, first, 1].item(), 0)

    def test_null_and_multiple_mentions_marginal(self):
        ex1 = example("7 7", "7")
        ex2 = example("8", NONE)
        w1, w2 = ex1.windows[0], ex2.windows[0]
        scores = torch.full((2, len(w1.ids), 2), -10000.)
        for i, j in w1.gold:
            scores[0, i, j-i] = 0
        scores[1, w2.starts.index(2), 0] = 0
        scores.requires_grad_()
        loss = marginal_loss(scores, [ex1, ex2])
        # log(3/2) for the repeated answer and log(2) for NONE.
        self.assertAlmostEqual(loss.item(), torch.log(torch.tensor(3.)).item()/2, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        candidate, = decode(ex1, scores[0:1].detach())
        self.assertEqual(candidate.text, "7")
        self.assertAlmostEqual(candidate.score, 0.693147, places=5)


class TestProtocol(unittest.TestCase):
    def test_metric_from_task(self):
        rows, pred = [], {}
        for v, pairs in {
            "Goods": [("13 тысяч", "13 тысяч"), (NONE, "1 лям"), ("8.5к", "8к"), ("шесть сотен", NONE), (NONE, NONE)],
            "Transport": [("3", "3")],
            "Realty": [("3", "3"), ("4", "5")],
            "Services": [("3", "3"), ("4", "5")],
        }.items():
            for t, p in pairs:
                cid = str(len(rows))
                rows.append(Chat(cid, v, (), t))
                pred[cid] = p
        res = evaluate(rows, pred)
        self.assertAlmostEqual(res["Goods"]["f1"], 1/3)
        self.assertAlmostEqual(res["macro_f1"], 7/12)

    def test_thresholds(self):
        rows, opts = [], {}
        for v in VERTICALS:
            rows.extend([Chat(v, v, (), "9"), Chat(v+"n", v, (), NONE)])
            opts[v] = [Candidate("9", 1, 0, 0, 1)]
            opts[v+"n"] = [Candidate("3", -1, 0, 0, 1)]
        thresholds = calibrate(rows, opts)
        self.assertEqual(evaluate(rows, decide(rows, opts, thresholds))["macro_f1"], 1.)

    def test_group_disjointness(self):
        rows = [Chat(str(i), "Goods", ((False, str(i)),), str(i)) for i in range(12)]
        validation = [rows[0]]
        train, cal = split_train(rows + [rows[1], Chat("1", "Goods", rows[1].messages, NONE),
                                         Chat("copy", "Goods", rows[2].messages, "2")],
                                 validation, .2, 42)
        self.assertEqual(len(train)+len(cal), 10)
        self.assertFalse({x.messages for x in train} & {x.messages for x in cal})
        self.assertFalse({x.id for x in train+cal} & {"0", "1"})

    def test_csv_format(self):
        rows = [Chat("007", "Goods", ((True, "100"), (False, "12,5к?"))),
                Chat("008", "Goods", ((True, "10"),))]
        values = {"007": "12,5к", "008": NONE}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            path = Path(d) / "ans.csv"
            write_submission(path, rows, values)
            self.assertIn('007,"12,5к"', path.read_text(encoding="utf-8"))
            self.assertEqual(check_submission(path, rows), values)
            for bad in ("007,100\n008,NONE", "007,\n008,NONE", "007,NONE\n007,NONE",
                        "007,NONE", "007,12,5к\n008,NONE", "7,NONE\n008,NONE"):
                path.write_text("chat_id,target_price\n"+bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    check_submission(path, rows)


if __name__ == "__main__":
    unittest.main()
