import unittest

import torch
from torch import nn

from cast.adapter import CAST
from cast.analysis import effective_rank
from cast.prepare import split_train
from cast.retention import select


class AnalysisTests(unittest.TestCase):
    def test_rank_and_topk(self):
        cast = CAST(nn.Sequential(nn.Linear(3, 3)), 3, targets=["0"])
        layer = cast.layers["0"]
        with torch.no_grad():
            layer.B.copy_(torch.eye(3))
            layer.A.copy_(torch.eye(3))
        self.assertEqual(effective_rank(layer), 0)
        self.assertEqual(select(cast, 2 / 9), 2)
        self.assertAlmostEqual(effective_rank(layer).item(), 2)
        select(cast, 1)
        self.assertAlmostEqual(effective_rank(layer).item(), 3)

    def test_disjoint(self):
        rows = [{"label": str(i % 2), "sentence": str(i)} for i in range(101)]
        test = [rows[0]]
        train, dev = split_train(rows + rows, ["0", "1"], test, 42)
        self.assertEqual(len(train), 90)
        self.assertEqual(len(dev), 10)
        self.assertEqual(len({r["sentence"] for r in train + dev + test}), 101)
        self.assertEqual(split_train(rows, ["0", "1"], test, 42), (train, dev))
