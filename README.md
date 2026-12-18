<h1 align="center">CAST</h1>

<p align="center">
  <strong>Beyond Adapter Expansion: Packing Multiple Tasks into Spare LoRA Capacity</strong><br>
  Shuangjie Fan, Chengxiang Huang, Zhiyuan Zhao, Piotr Koniusz, Junyu Gao, Di Hu<br>
  <strong>EMNLP 2026</strong>
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.emnlp-main.1570/">Paper</a> ·
  <a href="https://aclanthology.org/2026.emnlp-main.1570.pdf">PDF</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/experiments.md">Experiments</a> ·
  <a href="#citation">Citation</a>
</p>

**Continual Adaptation via Subspace Trimming (CAST)** trains a sequence of tasks in one fixed-size LoRA adapter. For each new task, CAST probes unused LoRA-B entries and finds a knee in the sorted update magnitudes to decide how many entries to allocate. Earlier tasks keep their learned weights. At inference, a semantic router selects a mixture of task masks from the input alone.

[![The three stages of CAST. A warm-up probe identifies free LoRA-B entries, semantic routing combines task masks, and training updates only the newly allocated entries.](assets/cast-framework.png)](https://aclanthology.org/2026.emnlp-main.1570.pdf#page=3)

*Figure 2 from the [paper](https://aclanthology.org/2026.emnlp-main.1570.pdf#page=3). The allocation matrix records which task owns each LoRA-B entry.*

## Quick start

### 1. Install

Use Python 3.11 and a PyTorch build compatible with your GPU.

```bash
git clone https://github.com/tPartf/CAST.git
cd CAST
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To check the installation on CPU without downloading model weights or datasets, run `python -m unittest discover -s tests -v`.

### 2. Prepare the data

Download the [CL Benchmark](https://github.com/cmnfriend/O-LoRA/tree/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/CL_Benchmark) files and create separate training, validation and test splits.

```bash
git clone --filter=blob:none --no-checkout https://github.com/cmnfriend/O-LoRA.git data/source
git -C data/source checkout 07117e1fc4a5f5ad9308a815a42cee8f46502dc8 -- CL_Benchmark
python -m cast.prepare data/source/CL_Benchmark data/benchmark
```

### 3. Train a shared adapter

This short run uses [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) on a GPU with BF16 support. It trains on **DBpedia → Amazon → Yahoo → AG News** and evaluates all tasks seen so far after each stage.

```bash
python -m cast.run --model Qwen/Qwen3-8B --chat --dtype bfloat16 \
  --data data/benchmark --order 1 --output outputs/check \
  --train-size 128 --dev-size 16 --test-size 32 --length 256 \
  --batch 4 --accum 1 --steps 12 --warmup 2 --eval-every 6
```

Each run needs a new output directory. The example writes the shared adapter to `outputs/check/adapter.pt` and the evaluation history to `outputs/check/results.json`.

## Inference

Give the model a prompt and the allowed labels. CAST returns the generated answer and routing weights without a task ID.

```bash
python -m cast.predict outputs/check/adapter.pt \
  'Which topic best describes this text? Options: World, Sports, Business, Science or Technology. Input: The team won the championship in overtime.'
```

## Experiments

The [experiment guide](docs/experiments.md) covers both backbones, all six task orders, checkpoint evaluation and multi-seed runs. It also explains how to reproduce the LoRA-B retention study and vary the rank and routing temperature.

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
