# REPVLM: Official PyTorch Implementation

This repository contains the implementation of our paper [Epistemic uncertainty for pre-trained VLMs via Riemannian flow matching](https://arxiv.org/abs/2601.21662), accepted at ICML 2026.

## Overview
Pre-trained vision–language models emit L2-normalized embeddings but no notion of how confident they are about each one. REPVLM fits an unconditional density on the embedding manifold itself — the unit hypersphere $\mathbb{S}^{d-1}$ — using a Riemannian flow-matching velocity field, and returns the negative log-likelihood under that density as a per-embedding epistemic uncertainty score. The signal is purely a property of where the embedding falls under the proxy distribution: no labels, no task supervision, no re-encoding of the raw image.

Separate flows are trained for the image and text modalities; at eval time both scores are combined to rank predictions for selective zero-shot classification. Because the score only consumes the (frozen) embedding, REPVLM slots into any pre-trained VLM without retraining the backbone.

This repo contains the REPVLM model and trainer, six comparable baselines (ProbVLM, W-CLIP, GMM, Conformity, Embedding-Norm, MC-Dropout) under a shared `adapt_image / adapt_text` interface, and the full proxy-train → embed → eval-classify → plot pipeline used to compare them across three proxy datasets and six downstream evaluation sets.

## Setup

Requires Python ≥ 3.14 and a CUDA GPU. Dependency resolution is handled by `uv`:

```bash
uv sync
```

Top-level dependencies: `torch`, `open-clip-torch`, `flow-matching`, `transformers`, `webdataset`, `matplotlib` (see [pyproject.toml](pyproject.toml)).

## Pipeline

The pipeline runs in five stages. Every output is gitignored.

### 1. Download datasets

```bash
scripts/download_data.sh                  # everything (3 proxy + 6 eval)
scripts/download_data.sh proxy            # only cc, datacomp, laion
scripts/download_data.sh eval             # only the eval sets
scripts/download_data.sh cifar100 food101 # named subset
```

Each `data/<name>/download.sh` pulls WebDataset tars (and a `classnames.txt` where applicable) from HuggingFace. The orchestrator skips a directory if any `.tar` is already present; remove stale partial tars before re-running.

**Proxy datasets** (image–caption, used to train density models): `cc`, `datacomp`, `laion`.
**Eval datasets** (image + class label, used for zero-shot classification): `cifar100`, `imagenet1k`, `imagenetr`, `imagenets`, `food101`, `objectnet`.

### 2. Cache OpenCLIP embeddings

```bash
scripts/cache.sh
```

Runs `embed.proxy` for the three proxy sets and `embed.eval` for the six eval sets using OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`). Produces:

```
embeddings/<proxy>/image.pth   embeddings/<proxy>/text.pth
embeddings/<eval>/image.pth    embeddings/<eval>/prompt.pth    embeddings/<eval>/target.pth
```

### 3. Train baselines

```bash
scripts/train_baselines.sh
```

Iterates over `{cc, datacomp, laion} × {0..4}` and trains/fits W-CLIP, GMM, Conformity and ProbVLM. Each method writes to `checkpoints/<proxy>/<method>/<seed>/`.

### 4. Train REPVLM

`scripts/train_repvlm.sh` is intentionally a **single-shot template** — REPVLM training is `~4×10⁵` optimizer steps and you'll typically want explicit scheduling. To match the eval grid, launch it once per combination:

```bash
for dataset in cc datacomp laion; do
    for seed in 0 1 2 3 4; do
        uv run -m train.repvlm --dataset $dataset --seed $seed
    done
done
```

REPVLM defaults to `--emb_dim 512` (matching ViT-B/32). Checkpoint path: `checkpoints/<proxy>/repvlm/<seed>/model.pth`.

### 5. Evaluate

```bash
scripts/eval.sh
```

Runs [eval.unc_rmv](eval/unc_rmv.py) for the six embedding-based methods (`norm`, `wclip`, `gmm`, `conformity`, `repvlm`, `probvlm`) across all proxy × eval × seed combinations. For each, computes per-image and per-prompt uncertainty, sorts the test set by combined uncertainty, and reports zero-shot accuracy at descending coverage levels. Results land in `results/cls/<eval>/<proxy>/<method>/<seed>.json`.

**MC-Dropout** is run separately because it re-encodes raw images instead of consuming cached embeddings:

```bash
for eval_ds in cifar100 imagenet1k imagenetr imagenets food101 objectnet; do
    for seed in 0 1 2 3 4; do
        uv run -m eval.mcdo --eval_ds $eval_ds --seed $seed
    done
done
```

A single MCDO run writes the same JSON under all three proxy paths (`cc`, `datacomp`, `laion`) since the method is proxy-independent.

### 6. Plot

```bash
uv run python plot.py
```

Aggregates the JSON files across seeds, computes mean ± std, and produces a 3 × 6 grid of accuracy-vs-rejected-fraction curves saved to [results.pdf](results.pdf).

## Methods

| Method | Module | Uncertainty signal | Needs training? |
|---|---|---|---|
| **REPVLM** (ours) | [models/repvlm](models/repvlm/model.py) | Negative log-likelihood under a Riemannian flow-matching density on S^(d-1) | Yes |
| ProbVLM | [models/probvlm](models/probvlm/model.py) | Sample variance from BayesCap heads with internal dropout | Yes |
| W-CLIP | [models/wclip](models/wclip/model.py) | Whitened Gaussian log-density | Fit (closed form) |
| GMM | [models/gmm](models/gmm/model.py) | K-component GMM log-density (per modality) | Fit (EM) |
| Conformity | [models/conformity](models/conformity/model.py) | Negative cosine similarity to modality mean | Fit (mean only) |
| Embedding-Norm | [models/norm](models/norm/model.py) | `1 / ‖z‖` of the un-normalized embedding | No |
| MC-Dropout | [eval/mcdo.py](eval/mcdo.py) | Per-pixel encoder dropout (p=0.2) at inference, std over 10 passes | No (re-encodes raw images) |

All six embedding-based methods expose the same interface:

```python
adapt_image(z_i) -> (z_i_normalized, uncertainty)
adapt_text(z_t)  -> (z_t_normalized, uncertainty)
```

…which is what makes the dispatcher in [eval/unc_rmv.py](eval/unc_rmv.py) clean.

## Repository layout

```
solver.py                Riemannian ODE solver + manifold log-likelihood (Hutchinson trace)
models/                  6 uncertainty models, one subpackage each
  repvlm/                  flow-matching MLP velocity field + sphere wrapper
  probvlm/                 BayesCap heads + temp-combined GenGauss loss
  {wclip,gmm,conformity,norm}/
train/                   one training/fitting script per method (CLI: --dataset --seed)
embed/                   {proxy,eval}.py – OpenCLIP feature extraction
eval/                    unc_rmv.py (cached-embedding eval), mcdo.py (raw-image eval)
custom_datasets/         WebDataset wrappers for proxy + eval sets
scripts/                 download_data, cache, train_baselines, train_repvlm,
                         train_probvlm, eval — one-line entry points for each stage
plot.py                  Aggregates results/cls/*.json into results.pdf
utils/                   seed, EMA, infiniteloop
```

## Notes

- All embedding-based methods write checkpoints under `checkpoints/<proxy_dataset>/<method>/<seed>/` and read embeddings from `embeddings/<dataset>/`. The eval loop assumes both directories follow that layout.
- `ViT-B-32` (`laion2b_s34b_b79k`) is hardcoded in [embed/proxy.py](embed/proxy.py), [embed/eval.py](embed/eval.py), and [eval/mcdo.py](eval/mcdo.py). Changing the backbone means re-caching embeddings and bumping `--emb_dim` for REPVLM.
- The REPVLM trainer uses `mp.set_start_method("fork")` with `num_workers=16`; some kernels deadlock under fork + CUDA. Switch to `forkserver` if you hit it.

## Citation

If you use this code or build on REPVLM, please cite:

```bibtex
@article{ju2026epistemic,
  title={Epistemic Uncertainty Quantification for Pre-trained VLMs via Riemannian Flow Matching},
  author={Ju, Li and Nautiyal, Mayank and Hellander, Andreas and Vats, Ekta and Singh, Prashant},
  journal={International Conference on Machine Learning},
  year={2026}
}
```
