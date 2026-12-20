import unittest
from types import SimpleNamespace

import numpy as np

from pipeline.service_stack import actions, load, measure
from pipeline.stack_ablation import SETS, select
from pipeline.stack_data import CORE, ROLE, anchor
from price.data import NONE
from price.metrics import Candidate


class Stack(unittest.TestCase):
    def test_feature_groups(self):
        x = np.arange(len(CORE)+len(ROLE)).reshape(1, 1, -1)
        self.assertEqual(select(x, SETS["compact"]).tolist(), [[[0, 1, 2, 3, 28, 29]]])
        self.assertEqual(select(x, SETS["collapsed"]).shape[-1], 33)
        np.testing.assert_array_equal(x, select(x, SETS["all"]))

    def test_numeric_alignment(self):
        spans = [SimpleNamespace(message=1, start=3, end=5)]
        for start, end in [(3, 5), (2, 4), (4, 8)]:
            self.assertEqual(anchor(Candidate("x", 0., 1, start, end), spans), (1, 3, 5))
        for msg, start, end in [(2, 3, 5), (1, 5, 6), (1, 2, 3)]:
            self.assertIsNone(anchor(Candidate("x", 0., msg, start, end), spans))

    def test_protected_and_invalid(self):
        data = dict(baseline=np.array([NONE, NONE, "12", "9", "8", NONE]),
                    valid=np.array([[True, False]] * 5 + [[False, False]]),
                    words=np.array([["12", "33"]] * 6),
                    protected=np.array([False, True, False, False, True, False]))
        scores = np.array([[.9, .99], [.9, .99], [.05, .99], [.03, .4], [.2, .4], [1., 1.]])
        outputs = actions(data, scores)
        self.assertEqual(outputs["selective"].tolist(), ["12", NONE, NONE, "9", "8", NONE])
        self.assertEqual(outputs["direct"].tolist(), ["12", "12", NONE, NONE, NONE, NONE])

    def test_exact_f1(self):
        data = dict(baseline=np.array([NONE, "4", NONE]), y=np.array(["12", "44", NONE]), other=.6)
        result = measure(data, np.array(["12", "4", NONE]))
        self.assertEqual(result["f1"], .5)
        self.assertAlmostEqual(result["macro"], .725)
        self.assertEqual((result["fixed"], result["broken"]), (1, 0))

    def test_labeled_only(self):
        with self.assertRaises(ValueError):
            load("test")
