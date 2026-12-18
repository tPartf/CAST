# CAST

**Beyond Adapter Expansion: Packing Multiple Tasks into Spare LoRA Capacity**

Shuangjie Fan, Chengxiang Huang, Zhiyuan Zhao, Piotr Koniusz, Junyu Gao and Di Hu

[EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1570/) · [PDF](https://aclanthology.org/2026.emnlp-main.1570.pdf)

This repository implements Continual Adaptation via Subspace Trimming from the paper. It contains a fresh PyTorch implementation, data preparation, six task orders, evaluation, and capacity diagnostics. The experiments below distinguish small integration checks from the full multi-seed study.

## How CAST works

1. **Probe free entries.** Each projection has a frozen random A, a shared B and one byte of ownership information per B entry. Task zero denotes free space. Probe only these entries, measure absolute displacement and restore B.
2. **Allocate by the knee.** Sort free-entry scores globally, normalize the curve and find the point farthest from the diagonal chord. Assign scores at or above that cutoff to the new task.
3. **Train and route.** Initialize a task vector from frozen prompt representations. Optimize the new vector and the assigned B entries. A fresh optimizer at each task prevents old momentum from moving frozen entries. At inference, cosine scores over learned vectors determine a different mixture of subspaces for each input. No task ID enters the router.

The adapter has fixed dimensions. Task vectors and evaluation records grow with the sequence.

## Installation

Use Python 3.11 and a PyTorch build appropriate for your accelerator. Run commands at the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Tests instantiate small Llama and Qwen3 models locally and require no downloads. The tested environment uses Python 3.11, PyTorch 2.10 and Transformers 5.12.1. The 8B runs require pretrained weights. Obtain access to [Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-8B) and authenticate with Hugging Face before using that backbone. A local Hugging Face model directory also works with `--model`.

## Prepare the benchmark

Use the data from [O-LoRA](https://github.com/cmnfriend/O-LoRA/tree/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/CL_Benchmark). Only the benchmark directory is checked out.

```bash
git clone --filter=blob:none --no-checkout https://github.com/cmnfriend/O-LoRA.git data/source
git -C data/source checkout 07117e1fc4a5f5ad9308a815a42cee8f46502dc8 -- CL_Benchmark
python -m cast.prepare data/source/CL_Benchmark data/benchmark
```

The upstream development and test files have identical contents for all 15 tasks at this revision. The preparation command keeps the test files for evaluation, removes duplicates and test inputs from the training pool, then makes stratified development splits. It targets up to 500 examples per class while aiming to leave 1,000 training examples. Small tasks such as CB and COPA use about 10% for validation. The split seed defaults to 42 and stays fixed across training seeds. The loader skips missing labels, including 131 MNLI test records. Each run records the actual counts.

## Run experiments

A short four-task check with reduced training and evaluation budgets runs as follows.

```bash
python -m cast.run --model Qwen/Qwen3-8B --data data/benchmark \
  --order 1 --chat --dtype bfloat16 --train-size 128 --dev-size 16 --test-size 32 \
  --batch 4 --accum 1 --steps 12 --eval-every 6 --warmup 2 --length 256 \
  --output outputs/check
```

Use a fresh output directory for each run. For Order 4 with the standard training settings, run

```bash
python -m cast.run --model Qwen/Qwen3-8B --chat --order 4 --seed 42 \
  --data data/benchmark --output outputs/order4
python -m cast.run --evaluate outputs/order4/adapter.pt \
  --data data/benchmark --output outputs/order4-reloaded
python -m cast.predict outputs/order4/adapter.pt \
  'Identify the sentiment. Options: Good, Bad. Input: A beautifully paced film.'
```

The checkpoint contains A, B, ownership, task vectors, run settings and accuracy history. It excludes the backbone and optimizer. Re-evaluation requires the same model and data. For a lower memory budget, reduce `--batch` and increase `--accum` proportionally. For CPU checks, use `--device cpu --dtype float32` and a small model.

`--chat` uses the tokenizer's template, disables thinking on Qwen3 and requests a label-only response. Omit it for plain completion prompts and base models without a chat template. The grid script enables it for Qwen3. The prediction command returns generated text and router weights.

### Six orders and three seeds

`scripts/grid.sh` launches one run per index. Indices 0–17 use Qwen3-8B and 18–35 use Llama-3.1-8B. Within each block, consecutive triples cover seeds 42, 43 and 44 for Orders 1 through 6. Orders 1–3 contain four tasks each and Orders 4–6 contain fifteen. See [the exact sequences](cast/data.py).

```bash
bash scripts/grid.sh 0 data/benchmark outputs/grid
# After completing the desired indices
python -m cast.summary outputs/grid/*/order-*/seed-*/results.json > outputs/summary.json
```

Each stage in `results.json` includes accuracy by task, average accuracy (AA), relative average forgetting (AF), router counts, allocation size, remaining capacity, effective rank and CUDA peak training allocation where available. Accuracies and forgetting are percentages. AF excludes tasks with zero historical peak and is null when undefined. Negative values represent improvement. The summary groups identical settings by order and reports sample standard deviations when multiple seeds are present.

### Diagnostics

- **Figure 1** — Train a fresh dense B, freeze it and sweep the top fractions of absolute B magnitudes. Repeat with `dbpedia`, `multirc`, `imdb` and `sst2`.
- **Rank and routing** — Change `--rank` to 8, 16 or 32, vary `--temperature`, or use `--argmax` for hard routing during evaluation.
- **Equations 19–20** — Compute the effective rank from two thin QR factorizations and a small SVD. This avoids forming dense weight updates.

```bash
python -m cast.retention --model meta-llama/Llama-3.1-8B --task dbpedia \
  --data data/benchmark --output outputs/retention-dbpedia
```

## Reproduction choices and limits

The paper leaves some implementation details open. The following choices make the experiments repeatable.

| Setting | Implementation |
| --- | --- |
| Adapter | Rank 32, frozen Kaiming-uniform A, zero B, unit scale, query and value projections by default |
| Probe | One SGD pass on 50% of sampled training examples, learning rate 0.0001, global knee including ties |
| Router | Mean final hidden state over prompt tokens, 32 examples for initialization, cosine temperature 0.01, cross-entropy weight 1 |
| Training mask | Soft mixture in the forward pass following §4.3, hard gradient mask from Eq. 15. Use `--hard-train` for a hard forward mask as in §4.4 |
| Training | AdamW, B learning rate 0.0001, vector learning rate 0.01, epsilon 0.0001, zero weight decay, gradient norm cap 1 |
| Schedule | Up to 300 updates, 30 linear warmup steps then linear decay. Check development loss every 10 updates with patience 50 |
| Sampling | Up to 1,000 training examples per task, batch 8, accumulation 8, maximum 512 tokens |
| Evaluation | Reconstructed instructions with label options, greedy generation, exact label match ignoring outer whitespace and case |
| Runtime | Single device, FP16 backbone by default, FP32 adapters and PyTorch loss scaling. The paper used four V100s with DeepSpeed ZeRO-2 |

The full tables and external continual-learning baselines have not been independently replicated here. Tiny-model checks test execution and isolation. Short training runs cannot establish the reported multi-seed accuracy or capacity.

## Citation

```bibtex
@inproceedings{fan-etal-2026-beyond,
  title = {Beyond Adapter Expansion: Packing Multiple Tasks into Spare {LoRA} Capacity},
  author = {Fan, Shuangjie and Huang, Chengxiang and Zhao, Zhiyuan and Koniusz, Piotr and Gao, Junyu and Hu, Di},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year = {2026},
  pages = {35766--35783},
  doi = {10.18653/2026.emnlp-main.1570},
  url = {https://aclanthology.org/2026.emnlp-main.1570/}
}
```
