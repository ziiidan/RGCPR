# RGCPR: Receiver-Guided Cached Prompt Relay

Official code for **Guard Before You Remember: Receiver-Guided Cached Prompt
Relay for Decentralized Continual Learning**, DAI 2026, by Ziming Wang,
Jianrong Wang, Dengcheng Hu, Qi Li, and Shiwen Lu (Tianjin University).
[Paper DOI](https://doi.org/10.1145/3872292.3872351) · [OpenReview](https://openreview.net/forum?id=YOgtIM6C9Y).

This repository contains the core implementation of Receiver-Guided Cached
Prompt Relay (RGCPR) for decentralized continual visual learning under
intermittent peer contact.

Here, a **deep visual prompt** is a trainable continuous tensor inserted into
selected layers of a frozen vision transformer. It is not a natural-language
instruction or an LLM prompt. Each agent maintains task-indexed local prompts,
exchanges prompt packets, caches relayed packets, constructs a receiver-side
proposal for the current task, and commits a guarded update to persistent local
prompt state.

## Included

- Frozen-ViT deep visual prompt learner for CIFAR-10 and CIFAR-100.
- Prompt packet descriptors, provenance, byte accounting, and contact relay.
- Bounded prompt cache and task-aware retrieval.
- Receiver-side proposal construction and utility evaluation.
- Accuracy-first risk Guard with mass-to-local pruning and persistent writeback.
- Deterministic data partitioning, contact traces, and reproducibility controls.
- Fixed CIFAR-10/CIFAR-100 smoke, tight-budget, and loose-budget configs.
- Non-IID mechanism ablation and same-state causal writeback stress launchers.
- Lightweight tests for the public method contract.

The release deliberately excludes datasets, pretrained weights, experiment
outputs, paper tables, plotting code, analysis notebooks, generated figures,
and local packaging utilities. See `RELEASE_SCOPE.md` for the full boundary.

## Method Identity

The final method is registered internally as:

```text
receiver_guided_vnext_cached_lru_guard_prune
```

The public launcher fixes the Guard parameters used by the reported method:

```text
current-task gain floor = -0.005
old-task risk budget    = 0.03
gain-to-risk credit     = 2.0
repair strategy         = mass-to-local pruning
proposal source         = native LRU cache retrieval
```

## Environment

The experiments require Python 3.11+, PyTorch, torchvision, NumPy, and PyYAML.
`requirements.txt` records the versions used for the formal runs. Install the
PyTorch CUDA build appropriate for the host before installing the remaining
packages when the default package index does not provide the required wheel.
A CUDA device is expected by the supplied image configs.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The image experiments use torchvision's ImageNet-1K pretrained ViT-B/16. Set
`ALLOW_WEIGHT_DOWNLOAD=1` only when the checkpoint is not already in the local
torch hub cache.

## Data

Place torchvision-compatible CIFAR archives or extracted directories under
`data/`. The repository does not redistribute either dataset.

To allow torchvision to download a missing dataset for a run, set
`DOWNLOAD_DATA=1`. The default is offline execution.

## Quick Start

Run static and core checks first:

```bash
python3 scripts/verify_release.py
python3 -m unittest discover -s tests -p 'test_*.py'
```

Check the CIFAR-10 smoke configuration without starting training:

```bash
env \
  DATA_ROOT="$PWD/data" \
  DOWNLOAD_DATA=0 \
  ALLOW_WEIGHT_DOWNLOAD=0 \
  bash scripts/run_rgcp.sh preflight
```

Run a small CIFAR-10 smoke experiment:

```bash
env \
  DATASET=cifar10 \
  DATA_ROOT="$PWD/data" \
  DOWNLOAD_DATA=0 \
  ALLOW_WEIGHT_DOWNLOAD=0 \
  OUTPUT_DIR=outputs/rgcpr_smoke \
  bash scripts/run_rgcp.sh smoke
```

Run the fixed three-seed method on the tight communication budget:

```bash
env \
  DATASET=cifar100 \
  BUDGET=tight \
  SEEDS="1 2 42" \
  DATA_ROOT="$PWD/data" \
  OUTPUT_DIR=outputs/rgcpr_cifar100_tight \
  bash scripts/run_rgcp.sh formal
```

## Mechanism Experiments

Inspect the full Non-IID ablation plan:

```bash
bash scripts/run_noniid_ablation.sh plan
```

Run its smoke subset:

```bash
env \
  DATA_ROOT="$PWD/data" \
  GPU_IDS="0 1" \
  OUTPUT_DIR=outputs/noniid_ablation \
  bash scripts/run_noniid_ablation.sh smoke
```

Inspect the paired Guard/no-Guard causal stress plan:

```bash
bash scripts/run_causal_writeback_stress.sh plan
```

The causal launcher first runs the Guard branch, records the selected event and
pre-writeback state hash, and then replays the no-Guard branch from that same
state. Raw run artifacts are written below the chosen `OUTPUT_DIR`; result
aggregation and plotting are intentionally outside this core-code release.

## Repository Layout

```text
rgcpr/semantic_prompt/       Core method and image simulation runtime
configs/                     Fixed public experiment configurations
scripts/run_rgcp.sh          Final method launcher
scripts/run_noniid_ablation.sh
scripts/run_causal_writeback_stress.sh
tests/test_core.py           Public contract and mechanism tests
run_rgcp.py                  Configurable Python entry point
```

## Citation and license

Use GitHub's **Cite this repository** action for the paper citation. The source
code is distributed under the [MIT license](LICENSE); the paper is licensed
separately under CC BY 4.0.
