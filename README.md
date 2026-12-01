# COMP 664 Final Project — Multimodal Disaster Classification

**When Does Multimodal Fusion Help? Cross-Event Generalization and Missing-Modality Robustness in Disaster Classification**

Team: Ye Mon, Kaw Bu, Christian Jahnel, Akil Dickerson, Jingxuan Wu.

This repository is a **public, curated migration** of a course research project developed before December 1, 2026. A new repository and new commits do **not** indicate that the experiments were conducted on the migration date.

Original project and full experiment archive: https://github.com/Johnny221B/comp664-project5-crisismmd

## Research questions

1. Does text-image late fusion improve informative/not-informative classification on both the official in-distribution CrisisMMD v2.0 evaluation and a held-out California Wildfires event?
2. Does training with modality dropout increase robustness when one modality is missing, and what trade-offs occur when both are available?

## Approach

- **Text-only:** frozen DistilBERT (768-dimensional leading-token representation)
- **Image-only:** frozen ImageNet ResNet-18 (512-dimensional pooled representation)
- **Late fusion:** concatenate embeddings and train an MLP (hidden dimension 256)
- **Modality dropout:** compare a matched presence-indicator control with a training variant that masks at most one modality with probability 0.2

The original study completed **30 formal runs** across ID/OOD protocols and random seeds 42, 123, and 2026. Primary metrics are Accuracy and Macro-F1. Analysis includes tweet-grouped paired bootstrap, exact McNemar testing, and Holm correction.

## Main results

| Protocol | Model | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| ID | Text only | 0.8557 ± 0.0040 | 0.8360 ± 0.0032 |
| ID | Image only | 0.8253 ± 0.0011 | 0.8013 ± 0.0025 |
| ID | Late fusion | **0.8931 ± 0.0051** | **0.8794 ± 0.0052** |
| California OOD | Text only | 0.7891 ± 0.0065 | 0.6735 ± 0.0027 |
| California OOD | Image only | 0.7883 ± 0.0087 | 0.7260 ± 0.0078 |
| California OOD | Late fusion | **0.8265 ± 0.0182** | **0.7577 ± 0.0167** |

Values are mean ± sample standard deviation across three seeds, not test-sample confidence intervals.

## Contents

- `src/`, `scripts/`: complete model, training, preprocessing, and analysis source code
- `configs/`: baseline and robustness experiment configurations
- `tests/`: automated verification suite
- `reports/`: methodology, audit, progress, and aggregated statistical analysis
- `results/tables/`: **aggregate** tabular results
- `figures/`: aggregate metrics, confusion matrices, and robustness visualizations

## Data and reproduction

CrisisMMD v2.0 is distributed by its creators. Download it from the official source, following the original repository's setup instructions. Install dependencies from `requirements.txt`, `requirements-m1.txt`, and the environment-matched PyTorch specification, then run:

```bash
python scripts/download_data.py --source official --data-root data/raw
python scripts/inspect_data.py --data-root data/raw --out reports/data_audit.md
python scripts/prepare_manifests.py
python scripts/validate_splits.py
python scripts/validate_content_leakage.py
python scripts/make_strict_manifests.py
python -m pytest -q
```

**Public-release scope:** The migration intentionally excludes original data manifests containing social-media content/paths, per-example predictions, source-image qualitative montages, raw checkpoints, and extensive machine logs. They remain in the original repository; consult dataset terms and privacy considerations before redistributing them. Some historical report paths may reference files not included in this curated public copy.

The original repository is the source of record for experiment provenance. Respect the CrisisMMD creators' dataset access and redistribution terms.
