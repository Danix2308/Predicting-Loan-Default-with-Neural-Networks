# Loan Default GNN Replication

This project tries to reproduce and understand the paper:

**"Attention-based dynamic multilayer graph neural networks for loan default
prediction"**, European Journal of Operational Research, using Freddie Mac
Single-Family Loan-Level data.

The repository has two goals:

1. **Replication**: rebuild the paper's loan-default GNN pipeline as closely as
   possible from the paper and the public official code.
2. **Investigation**: document where exact replication was not possible, then
   test practical improvements such as better graph connectors, thresholding,
   class-imbalance losses, and target encoding.

If you are new to neural networks, start with the docs in order. They explain
the project without assuming graph neural network experience.

## Reading Order

| File | Purpose |
| --- | --- |
| `docs/00_start_here.md` | Plain-English overview of the project |
| `docs/01_data_pipeline.md` | What the Freddie Mac data is and how labels are built |
| `docs/02_graphs_and_snapshots.md` | How loans become graph nodes and monthly snapshots |
| `docs/03_models_plain_english.md` | How each model works, from simple baselines to GAT-LSTM-ATT |
| `docs/04_paper_replication.md` | The exact paper method we tried to reproduce |
| `docs/05_innovation_attempts.md` | Our reconstruction choices and improvement attempts |
| `docs/06_results_summary.md` | What worked, what did not, and the main metrics |
| `docs/07_hardware_limits.md` | PC/GPU limits, failed runs, and why edge caps were used |
| `docs/08_how_to_run.md` | Commands to reproduce the main local experiments |

## Current Project Shape

```text
.
|-- run_replication.py          # Main command-line entrypoint
|-- src/                        # Data, graph, model, and training code
|-- docs/                       # Beginner-friendly explanation and project map
|-- paper_notes/                # Paper/code-reading notes and detailed audit trail
|-- results/                    # Metric summaries and run outputs
|-- data/                       # Local raw/processed data, not meant for Git
|-- logs/                       # Local run logs, not meant for Git
|-- official_code/              # Optional local clone of official repo, not pushed
|-- official_code_extracted/    # Extracted official notebook/code fragments
`-- .venv-torch/                # Local PyTorch environment, not meant for Git
```

## Short Result Summary

The best completed **paper-faithful local GNN** reached:

- AUC: about `0.878`
- strict default-class F1: about `0.346`

The best completed **GNN innovation run** reached:

- AUC: about `0.902`
- strict default-class F1: about `0.367`

The best completed **non-GNN innovation model** reached:

- AUC: about `0.938`
- strict default-class F1: about `0.613`

The paper reports F1 around `0.8`, but it does not fully expose the F1
averaging/thresholding convention in the public code. Our strict default-class
F1 is therefore not directly comparable to the paper's reported F1 without that
missing detail.

## Important Honesty Notes

- The official public repo was useful, but not directly executable end-to-end.
  Some notebooks contain missing variables or placeholders.
- The historical official commits revealed the double-layer graph construction:
  every loan is duplicated into an area layer and a company layer, with twin
  edges connecting the two copies.
- The paper-scale double-layer graph has tens of millions of edges. On this PC
  we used edge caps and sampled subsets to make the experiments runnable.
- The strongest F1 result came from a tabular innovation model, not from the
  GNN. That result should be reported as an improvement attempt, not as the
  paper replication.

## Local Environment

The working local environment is a project-local PyTorch venv:

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py --help
```

PyTorch with CUDA was installed successfully, but the local GPU is much smaller
than the paper's reported NVIDIA A100 40 GB setup. See
`docs/07_hardware_limits.md`.

## Data

The raw Freddie Mac ZIP files and processed CSV panels are local-only. They are
not included in Git because of size and data-redistribution concerns. The
project includes download/verification and preparation commands, but a future
reader must obtain the Freddie Mac files separately.

The full paper PDF, extracted paper text, and page screenshots are also
local-only. The repository includes our notes and method mapping instead.

## Main Entry Point

```powershell
cd "C:\Users\Daniel\Downloads\test - For research and project building automatisation\project\side_work\dymgnn_freddie_replication"
.\.venv-torch\Scripts\python.exe run_replication.py --help
```

For the recommended run sequence, see `docs/08_how_to_run.md`.
