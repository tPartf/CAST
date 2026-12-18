[← CAST](../README.md) · [Paper](https://aclanthology.org/2026.emnlp-main.1570.pdf)

# Experiment guide

Follow the [installation and data preparation steps](../README.md#quick-start) first. Run the commands below from the repository root and choose a fresh output directory for each run.

## Train and evaluate

Orders 1–3 cover four classification tasks. Orders 4–6 cover fifteen tasks, including natural language inference, sentiment analysis and question answering. [Task order definitions](../cast/data.py) follow Table 12.

### Qwen3-8B

```bash
python -m cast.run --model Qwen/Qwen3-8B --chat \
  --order 4 --seed 42 --data data/benchmark --output outputs/qwen-order4
```

The `--chat` flag applies the tokenizer's chat template, disables thinking on Qwen3 and requests a single label. Use `--model` with a local model directory to work offline.

### Llama 3.1 8B

Request access to [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B) and authenticate with Hugging Face before downloading the weights. The base model uses plain completion prompts.

```bash
python -m cast.run --model meta-llama/Llama-3.1-8B \
  --order 4 --seed 42 --data data/benchmark --output outputs/llama-order4
```

### Evaluate a saved checkpoint

```bash
python -m cast.run --evaluate outputs/qwen-order4/adapter.pt \
  --data data/benchmark --output outputs/qwen-order4-eval
```

The checkpoint stores the LoRA factors, ownership matrix, task vectors, training settings and accuracy history. The evaluator reloads the original backbone separately. Use the same dataset splits to compare runs. Optimizer state is omitted.

## Run multiple seeds

Each invocation of [grid.sh](../scripts/grid.sh) runs one combination of backbone, order and seed. The script selects the appropriate prompt format for each model.

| Backbone | Orders 1–3 | Orders 4–6 |
| --- | --- | --- |
| Qwen3-8B | 0–8 | 9–17 |
| Llama 3.1 8B | 18–26 | 27–35 |

Each group of three consecutive indices runs seeds 42, 43 and 44 for one order. To run Order 1 on Qwen3-8B and aggregate the three runs, use

```bash
for index in 0 1 2; do
  bash scripts/grid.sh "$index" data/benchmark outputs/grid
done
python -m cast.summary outputs/grid/*/order-*/seed-*/results.json > outputs/summary.json
```

The summary groups runs by order and configuration. It reports means and sample standard deviations across seeds, and rejects duplicate seeds within a group.

## Read the outputs

After each task, CAST evaluates all tasks seen so far. The latest checkpoint replaces the previous `adapter.pt`, while `results.json` keeps the full stage history.

| Field | Interpretation |
| --- | --- |
| `accuracy`, `aa` | Per-task accuracy and its unweighted mean, in percent |
| `af`, `af_tasks` | Mean relative drop from each earlier task's historical peak and the number of eligible tasks. Zero peaks are excluded. Negative values indicate improvement |
| `routing_counts` | Counts of top-ranked task vectors for each evaluation task, in training order |
| `allocated`, `idle_fraction` | Newly assigned LoRA-B entries and the fraction still available |
| `effective_rank` | Mean entropy-based rank across projections, computed with QR and SVD following Equations 19–20 |
| `training_peak_bytes` | Peak CUDA allocation during training, when available |

## Ablations

**LoRA-B retention (Figure 1).** Train a dense B on a single task and measure accuracy while retaining progressively smaller fractions of its largest absolute entries. The command writes `retention.json`. Supported tasks are `dbpedia`, `multirc`, `imdb` and `sst2`.

```bash
python -m cast.retention --model meta-llama/Llama-3.1-8B \
  --data data/benchmark --task dbpedia --output outputs/retention-dbpedia
```

**Rank and routing.** Pass these flags when starting a new training run. The evaluator restores the settings saved in the checkpoint.

| Flag | Purpose |
| --- | --- |
| `--rank` | Set the LoRA rank to 8, 16 or 32 for the rank study |
| `--temperature` | Control the sharpness of cosine routing |
| `--argmax` | Activate only the highest-scoring task at inference |
| `--hard-train` | Use the current task's hard mask in the training forward pass |
| `--probe-fraction` | Change the fraction of training examples used for the warm-up probe |

## Data splits

At the [pinned upstream revision](https://github.com/cmnfriend/O-LoRA/tree/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/CL_Benchmark), development and test files are identical across all 15 tasks. To keep test data out of early stopping, [cast.prepare](../cast/prepare.py) filters duplicate and test inputs from the training pool and creates a stratified validation split.

The split seed defaults to 42 and stays fixed across training runs. The preparation script reserves up to 500 examples per class while aiming to leave 1,000 training examples. Small tasks such as CB and COPA reserve about 10% for validation. The loader skips missing labels, including 131 MNLI test records. The `samples` field records the counts for each split.

## Implementation settings

This implementation runs on one device. The paper used four V100 GPUs with DeepSpeed ZeRO-2. The table documents the defaults, including choices where the paper leaves details open.

| Component | Default |
| --- | --- |
| Adapter | Rank 32, frozen Kaiming-uniform A, zero-initialized B, unit scale, query and value projections |
| Allocation | One SGD pass on half the sampled training data at a learning rate of 0.0001. Use a global knee threshold and include ties |
| Router | Mean final hidden state over prompt tokens, 32 examples for initialization, cosine temperature 0.01, cross-entropy weight 1 |
| Mask | Soft forward mixture as in §4.3, hard gradient mask as in Equation 15. Earlier task vectors remain frozen |
| Optimizer | AdamW with learning rates of 0.0001 for B and 0.01 for task vectors, epsilon 0.0001, zero weight decay, gradient norm cap 1 |
| Schedule | Up to 300 updates with 30 linear warmup steps followed by linear decay. Validate every 10 updates with patience 50 |
| Sampling | Up to 1,000 training examples per task, batch size 8, gradient accumulation 8, maximum length 512 tokens |
| Decoding | Greedy generation, exact label match ignoring outer whitespace and case |
| Precision | FP16 backbone, FP32 adapters and PyTorch loss scaling |

For lower GPU memory use, reduce `--batch` and increase `--accum` proportionally. For a CPU check, use a small model with `--device cpu --dtype float32`. The tested environment uses Python 3.11, PyTorch 2.10 and Transformers 5.12.1.

See `python -m cast.run --help` for all training flags.
