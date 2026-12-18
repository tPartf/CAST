import unittest
from types import SimpleNamespace

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from cast.adapter import CAST, Projection, knee
from cast.data import ORDERS, PATHS, Example, batch
from cast.engine import Trainer, metrics
from cast.run import parser


class CoreTests(unittest.TestCase):
    def test_knee(self):
        scores = torch.tensor([0.0, 10.0, 1.0, 1.0, 0.5, 5.0])
        self.assertEqual(knee(scores).item(), 1)
        self.assertEqual(knee(torch.tensor([2.0])).item(), 2)
        self.assertEqual(knee(torch.ones(10)).item(), 1)
        with self.assertRaises(RuntimeError):
            knee(torch.zeros(4))
        with self.assertRaises(RuntimeError):
            knee(torch.empty(0))
        with self.assertRaises(FloatingPointError):
            knee(torch.tensor([float("nan")]))

    def test_dynamic_mask(self):
        layer = Projection(nn.Linear(2, 2, bias=False), 2, 0.5)
        with torch.no_grad():
            layer.base.weight.zero_()
            layer.A.copy_(torch.eye(2))
            layer.B.fill_(2)
            layer.owner.copy_(torch.tensor([[1, 2], [0, 1]]))
        x = torch.tensor([[[4.0, 8.0]], [[4.0, 8.0]]])
        layer.mode = torch.tensor([[0.25, 0.75], [1.0, 0.0]], requires_grad=True)
        y = layer(x)
        torch.testing.assert_close(y, torch.tensor([[[7.0, 2.0]], [[4.0, 8.0]]]))
        y.sum().backward()
        self.assertIsNotNone(layer.mode.grad)
        self.assertEqual(layer.B.grad[1, 0].item(), 0.0)

    def test_probe_rollback(self):
        cast = CAST(nn.Sequential(nn.Linear(4, 4)), 2, targets=["0"])
        b = cast.matrices[0]

        @torch.no_grad()
        def fail():
            b.fill_(1)
            raise ValueError("probe failed")

        with self.assertRaises(ValueError):
            cast.allocate(torch.ones(4), fail)
        self.assertEqual(b.count_nonzero(), 0)
        self.assertIsNone(cast.layers["0"].mode)
        self.assertEqual(len(cast.vectors), 0)

    def test_metrics(self):
        report = metrics([{"a": 50}, {"a": 80, "b": 25}, {"a": 40, "b": 30, "c": 80}])
        self.assertEqual(report["aa"], 50)
        self.assertEqual(report["af"], 15)
        self.assertIsNone(metrics([{"a": 0}, {"a": 10, "b": 40}])["af"])

    def test_orders(self):
        for order, tasks in ORDERS.items():
            names = tasks.split()
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(
                set(names), set(PATHS) if order > 3 else {"dbpedia", "amazon", "agnews", "yahoo"}
            )

    def test_padding(self):
        rows = [Example([1, 2], [3, 4], "a"), Example([5], [6, 4], "b")]
        self.assertEqual(batch(rows, 0, "cpu")["input_ids"].tolist(), [[1, 2], [0, 5]])
        labels = batch(rows, 0, "cpu", True)["labels"]
        self.assertEqual(labels.tolist(), [[-100, -100, 3, 4], [-100, 6, 4, -100]])


class BackboneTests(unittest.TestCase):
    def exercise(self, config_cls, model_cls, hard):
        torch.manual_seed(10)
        config = config_cls(
            vocab_size=50,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        model = model_cls(config)
        cast = CAST(model, rank=4)
        args = parser().parse_args(
            [
                "--output",
                "unused",
                "--data",
                "unused",
                "--dtype",
                "float32",
                "--steps",
                "2",
                "--accum",
                "2",
                "--batch",
                "2",
                "--warmup",
                "1",
                "--max-new-tokens",
                "2",
                "--probe-lr",
                "0.1",
            ]
        )
        args.hard_train = hard
        tok = SimpleNamespace(pad_token_id=0, batch_decode=lambda x, **kw: ["x"] * len(x))
        trainer = Trainer(cast, tok, args)
        first = [Example([1, 8, i], [7, 2], "x") for i in range(10, 18)]
        second = [Example([1, 9, i, 4], [6, 2], "x") for i in range(20, 28)]
        trainer.train_task(first, first[:2])
        original = cast.snapshot()
        self.assertGreater(sum(b.count_nonzero() for b in cast.matrices), 0)
        trainer.train_task(second, second[:2])
        for name, layer in cast.layers.items():
            old = original["layers"][name]
            owned = old["owner"] == 1
            self.assertTrue(torch.equal(layer.A, old["A"]))
            self.assertTrue(torch.equal(layer.owner == 1, owned))
            self.assertTrue(torch.equal(layer.B[owned], old["B"][owned]))
            self.assertEqual(layer.B[layer.owner == 0].count_nonzero(), 0)
        self.assertTrue(torch.equal(original["vectors"][0], cast.vectors[0]))
        state = cast.snapshot()
        prompts = trainer.inputs([first[0], second[0]])

        def forward():
            weights = cast.route(cast.features(**prompts)).softmax(-1)
            with cast.activate(weights):
                return model(**prompts).logits.detach()

        expected = forward()
        with torch.no_grad():
            cast.matrices[0].zero_()
        cast.restore(state)
        torch.testing.assert_close(forward(), expected)
        score, counts = trainer.evaluate([first[0], second[0]])
        self.assertEqual(score, 100)
        self.assertEqual(sum(counts), 2)

    def test_qwen(self):
        self.exercise(Qwen3Config, Qwen3ForCausalLM, False)

    def test_llama(self):
        self.exercise(LlamaConfig, LlamaForCausalLM, True)


if __name__ == "__main__":
    unittest.main()
