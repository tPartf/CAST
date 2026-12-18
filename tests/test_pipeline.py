"""Offline command-line regression using a tiny local model and invented inputs."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from cast.data import PATHS
from cast.run import main
from cast.summary import summarize


def tiny_model(folder):
    vocab = ["[UNK]", "[EOS]", "[PAD]", "hot", "cold", "topic", "sentiment"]
    vocab.extend(str(i) for i in range(12))
    raw = Tokenizer(WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]", pad_token="[PAD]"
    )
    tok.chat_template = "{{ messages[0]['content'] }} Answer"
    tok.save_pretrained(folder)
    config = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        pad_token_id=2,
        eos_token_id=1,
        bos_token_id=0,
    )
    Qwen3ForCausalLM(config).save_pretrained(folder)


def dataset(root):
    labels = ["hot", "cold"]
    for name in ("dbpedia", "amazon"):
        folder = root / PATHS[name]
        folder.mkdir(parents=True)
        (folder / "labels.json").write_text(json.dumps(labels))
        for split, samples in (
            ("train", range(8)),
            ("dev", range(8, 10)),
            ("test", range(10, 12)),
        ):
            rows = [{"sentence": str(i), "label": labels[i % 2]} for i in samples]
            (folder / f"{split}.json").write_text(json.dumps(rows))


class PipelineTest(unittest.TestCase):
    def test_reload_and_report(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tiny_model(root / "model")
            dataset(root / "data")
            common = ["cast.run", "--data", str(root / "data"), "--device", "cpu"]
            train = [
                "--model",
                str(root / "model"),
                "--chat",
                "--dtype",
                "float32",
                "--batch",
                "2",
                "--steps",
                "2",
                "--accum",
                "1",
                "--task-limit",
                "2",
                "--max-new-tokens",
                "2",
                "--rank",
                "4",
                "--output",
                str(root / "run"),
            ]
            reload = ["--evaluate", str(root / "run/adapter.pt"), "--output", str(root / "eval")]
            for command in (train, reload):
                with patch.object(sys, "argv", common + command), redirect_stdout(io.StringIO()):
                    main()
            path = root / "run/results.json"
            stages = json.loads(path.read_text())["stages"]
            self.assertEqual(len(stages), 2)
            check = json.loads((root / "eval/results.json").read_text())["stages"][-1]
            for key in ("accuracy", "routing_counts", "aa", "af", "effective_rank"):
                self.assertEqual(stages[-1][key], check[key])
            self.assertEqual(summarize([path])[0]["aa"]["mean"], stages[-1]["aa"])
            with self.assertRaises(ValueError):
                summarize([path, path])
