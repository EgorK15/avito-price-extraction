import unittest

import numpy as np
import torch

from pipeline.listwise_eval import standalone
from pipeline.listwise_service import K, batches, objective, supervise
from price.data import Chat, NONE
from price.metrics import Candidate
from price.verifier import Marked


class GroupRanking(unittest.TestCase):
    def test_padding_and_gradients(self):
        x = torch.zeros(3, requires_grad=True)
        loss = objective(x, ([0, 0, 1], [0, 1, 0]), torch.tensor([1, K]))
        self.assertAlmostEqual(loss.item(), (np.log(3)+np.log(2))/2, places=6)
        loss.backward()
        self.assertTrue(torch.allclose(x.grad, torch.tensor([1/6, -1/3, 1/4])))

    def test_absent_price_is_not_a_negative(self):
        rows = [Chat(str(i), "Services", ((False, "1 2"),), y)
                for i, y in enumerate(("1", "2", NONE))]
        candidates = {r.id: [Candidate("1", 0., 0, 0, 1)] for r in rows}
        groups = {r.id: [Marked(r.id, 0, [1, 2])] for r in rows}
        usable, labels = supervise(rows, candidates, groups)
        self.assertEqual(labels, {"0": 0, "2": K})
        self.assertEqual(set(usable), set(labels))
        pred = standalone(rows, candidates, np.array([[.2, 1], [-.2, 3], [-.1, 0]]))
        self.assertEqual(pred, {"0": "1", "1": NONE, "2": NONE})

    def test_batches_keep_each_chat_together(self):
        groups = {str(i): [Marked(str(i), j, [1] * (80 + i % 3 * 80)) for j in range(5)]
                  for i in range(32)}
        seen = []
        for batch in batches(groups, 127):
            flat = [x for group in batch for x in group]
            self.assertLessEqual(len(flat), 32)
            self.assertLessEqual(len(flat)*max(len(x.ids) for x in flat), 4096)
            for group in batch:
                self.assertEqual(groups[group[0].cid], group)
                seen.append(group[0].cid)
        self.assertCountEqual(seen, groups.keys())
