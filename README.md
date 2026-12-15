# SibylKV

SibylKV speeds up sparse attention when several requests read the same long document. It picks pages for all of them in one indexer pass and reads each picked page from GPU memory once.

Course project for CMSC828G at the University of Maryland, by Akhilesh Puranam, Anirban Dey and Kirtan Patel.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install flashinfer-python   # for the optimized kernels and the FlashInfer baselines
pytest tests/
```

The tests check every GPU kernel against a plain PyTorch reference. Tests that need CUDA or FlashInfer are skipped when those are missing.

## The idea

Sibling requests share a prefix: best-of-n samples, GRPO rollout groups, or many users asking about the same document. Sparse attention normally runs per request. Each sibling scans the whole prefix to choose its pages, then reads those pages on its own. With 32 siblings that is 32 scans, and many of the same pages get read again and again.

Siblings pick many of the same pages. At 16 siblings, all of them together pick only 1.75 to 2.12 times as many distinct pages as one sibling does. SibylKV uses that overlap in three steps:

1. One indexer pass scores every page for all siblings at once.
2. Each sibling keeps its own top-k pages (1/32 of the 64-token pages, so 128 of 4,096 at 256K).
3. The union of those pages is read once. A per-sibling mask keeps each sibling attending to its own pages only, so the output matches running each sibling alone (max error 1.37e-6).

A small sharing bonus adds to a page's score when other siblings picked it too. It shrinks the union to a median 0.59 times that of plain top-k, and the KL divergence to dense attention stays between 0.002 and 0.006.

The indexer is a lightning indexer trained per layer by distillation from Qwen2.5-7B-Instruct-1M. In a test with 32 hidden passcodes it finds 95 to 100 percent of them, from 8K up to 256K tokens.

## Results

Speed-up over Hydragen for one decode step at 256K with 32 siblings (above 1 means SibylKV is faster):

| GPU | Default setting (page 64, k 1/32) | Best setting |
|---|---|---|
| RTX A5000 | 1.43 to 1.65x | 2.87x |
| H100 | 0.99 to 1.20x | 1.69x |

At 128K on the A5000 the speed-up is 1.19 to 1.52x. The gain is larger on the A5000 because its memory is slower, so each byte SibylKV avoids reading saves more time.

SibylKV loses at 64K (0.36 to 0.93x), where the prefix is short enough that reading all of it is cheap. Choosing pages now takes 54 to 65 percent of each step, so selection is the next thing to speed up.

## Also in this repo

The long-context work has three more parts, kept separate from the main idea:

- FP8 and INT4 KV storage, written during prefill. FP8 loses no accuracy and lets a 128K group fit on one 24 GB A5000.
- Sharded decode across GPUs with an exact log-sum-exp merge. Splitting rarely pays: on the A5000 two GPUs win only at 256K with 32 siblings, and on the H100 one GPU always wins.
- A scheduler that compresses a group before splitting it. On 4 A5000s it finished a mixed workload of 8 groups 28 percent sooner than a size-only rule.

## Layout

| Path | What is there |
|---|---|
| `sibylkv/` | The method: selection, union gather, Triton kernels (`kernels/`), KV quantization, sharding, cost model, scheduler |
| `sibylkv_exp/` | Experiment code: workloads, the needle and fidelity evaluation, indexer training |
| `scripts/` | Entry points for every experiment, plus Slurm scripts for UMIACS Nexus (`umiacs_*`) and Zaratan (`zaratan_*`) |
| `configs/` | Sweep and evaluation grids as JSON |
| `data/docs/` | Seven public-domain books used as long documents |
| `results/` | CSV and JSON outputs behind every number above |
| `tests/` | Unit and kernel tests |

## Running the experiments

Each script explains its flags at the top of the file and with `--help`.

```bash
# Overlap between siblings (16K prefix, oracle selection)
python scripts/run_sweep.py configs/sweeps/overlap_main.json

# Accuracy with the trained indexer (needle and fidelity tasks)
python scripts/run_sparse_eval.py configs/sparse_eval/acc_grid_128k.json

# Kernel race against Hydragen and FlashInfer
python scripts/bench_kernels.py --help

# Train the lightning indexer (one A5000)
sbatch scripts/umiacs_train_indexer.sbatch
```

The long-context runs use Qwen2.5-7B-Instruct-1M and need a 24 GB GPU or larger. The overlap study used Qwen2.5-1.5B-Instruct and Llama-3.1-8B-Instruct at 16K.

## Limits

Timings are for one attention layer and one decode step, not end to end. The speed races use oracle page picks with the sharing bonus, and the trained indexer's accuracy is measured separately. The 256K test book was part of the indexer's training data, so the 256K accuracy is optimistic.
