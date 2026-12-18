"""Read pre-split CL_Benchmark files and build instruction/answer tokens."""

import json
import random
from collections import Counter
from dataclasses import dataclass

import torch

ORDERS = {
    1: "dbpedia amazon yahoo agnews",
    2: "dbpedia amazon agnews yahoo",
    3: "yahoo amazon agnews dbpedia",
    4: "mnli cb wic copa qqp boolq rte imdb yelp amazon sst2 dbpedia agnews multirc yahoo",
    5: "multirc boolq wic mnli cb copa qqp rte imdb sst2 dbpedia agnews yelp amazon yahoo",
    6: "yelp amazon mnli cb copa qqp rte imdb sst2 dbpedia agnews yahoo multirc boolq wic",
}
PATHS = {
    "dbpedia": "TC/dbpedia",
    "agnews": "TC/agnews",
    "yahoo": "TC/yahoo",
    "yelp": "SC/yelp",
    "amazon": "SC/amazon",
    "imdb": "SC/IMDB",
    "sst2": "SC/SST-2",
    "mnli": "NLI/MNLI",
    "cb": "NLI/CB",
    "rte": "NLI/RTE",
    "wic": "WiC/WiC",
    "copa": "COPA/COPA",
    "qqp": "QQP/QQP",
    "boolq": "BoolQA/BoolQA",
    "multirc": "MultiRC/MultiRC",
}
PROMPTS = {
    "TC": "Which topic best describes this text?",
    "SC": "Identify the sentiment expressed in this text.",
    "NLI": "Which logical relation holds between the two sentences?",
    "WiC": "Does the word have the same meaning in both contexts?",
    "COPA": "Select the more plausible alternative.",
    "QQP": "Are the two questions equivalent in meaning?",
    "BoolQA": "Based on the passage, is the claim true?",
    "MultiRC": "Does the passage support the proposed answer to the question?",
}


@dataclass
class Example:
    prompt: list[int]
    answer: list[int]
    label: str


def load_task(root, name, tokenizer, args):
    folder = root / PATHS[name]
    labels = json.loads((folder / "labels.json").read_text())
    instruction = PROMPTS[PATHS[name].split("/")[0]]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    question = f"{instruction}\nOptions: {', '.join(labels)}\nInput:\n"
    if args.chat:
        marker = "{input_text}"
        content = question + marker + "\nReturn exactly one option. Output only the label."
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        left, right = formatted.split(marker)
        prefix, suffix = encode(left), encode(right)
    else:
        prefix = tokenizer.encode(question)
        suffix = encode("\nAnswer:\n")
    answers = {s: encode(s) + [tokenizer.eos_token_id] for s in labels}
    budget = args.length - len(prefix) - len(suffix) - max(map(len, answers.values()))
    if budget < 1:
        raise ValueError(f"Increase --length for {name}")

    def example(row):
        ids = encode(row["sentence"])
        if len(ids) > budget:
            # Preserve both the start of a passage and any trailing question.
            half = budget // 2
            ids = ids[:half] + ids[-(budget - half) :]
        return Example(prefix + ids + suffix, answers[row["label"]], row["label"])

    splits, stats, held_out = {}, {}, set()
    for split, limit in (
        ("test", args.test_size),
        ("dev", args.dev_size),
        ("train", args.train_size),
    ):
        rows = json.loads((folder / f"{split}.json").read_text())
        rng = random.Random(f"{args.seed}/{name}/{split}")
        rng.shuffle(rows)
        used, missing, overlaps = Counter(), 0, 0
        selected = []
        for row in rows:
            label = row["label"]
            if label in ("-", None, ""):
                missing += 1
                continue
            if label not in answers:
                raise ValueError(f"{name}/{split}: unexpected label {label!r}")
            if row["sentence"] in held_out:
                overlaps += 1
                continue
            if limit and len(selected) >= limit:
                continue
            if split == "dev" and used[label] >= args.dev_per_class:
                continue
            selected.append(example(row))
            used[label] += 1
        if not selected:
            raise ValueError(
                f"No disjoint labeled examples in {name}/{split}. "
                "Run python -m cast.prepare on the original benchmark."
            )
        held_out.update(row["sentence"] for row in rows)
        splits[split] = selected
        stats[split] = {
            "used": len(selected),
            "missing": missing,
            "overlaps": overlaps,
            "by_label": dict(used),
        }
    return splits, stats


def batch(rows, pad, device, supervised=False):
    """Right pad for teacher forcing, left pad for cached generation."""
    sequences = [r.prompt + r.answer if supervised else r.prompt for r in rows]
    width = max(map(len, sequences))
    ids, masks, labels = [], [], []
    for row, seq in zip(rows, sequences):
        n = width - len(seq)
        if supervised:
            ids.append(seq + [pad] * n)
            masks.append([1] * len(seq) + [0] * n)
            labels.append([-100] * len(row.prompt) + row.answer + [-100] * n)
        else:
            ids.append([pad] * n + seq)
            masks.append([0] * n + [1] * len(seq))
    result = {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(masks, device=device),
    }
    if supervised:
        result["labels"] = torch.tensor(labels, device=device)
    return result
