"""Route a prompt using an adapter checkpoint without providing a task ID."""

import argparse
import json

import torch

from .data import ORDERS, Example
from .run import setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("prompt", help="Instruction, permitted labels, and input text")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli = parser.parse_args()
    saved = torch.load(cli.checkpoint, map_location="cpu", weights_only=True)
    args = argparse.Namespace(**saved["config"], device=cli.device)
    trainer = setup(args)
    trainer.cast.restore(saved["adapter"])
    tok = trainer.tokenizer
    if getattr(args, "chat", False):
        prompt = tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": cli.prompt + "\nReturn exactly one option. Output only the label.",
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(prompt, add_special_tokens=False)
    else:
        ids = tok.encode(cli.prompt + "\nAnswer:\n")
    if len(ids) > args.length:
        parser.error(f"Prompt exceeds {args.length} tokens")
    result, weights = trainer.predict(trainer.inputs([Example(ids, [], "")]))
    routes = dict(zip(ORDERS[args.order].split(), weights[0].tolist()))
    print(json.dumps({"prediction": result[0], "weights": routes}, ensure_ascii=False))


if __name__ == "__main__":
    main()
