# Results Summary

This document summarizes the main completed models.

## Main Takeaway

The project produced strong AUC results but did not reproduce the paper's F1
under strict default-class F1.

Best completed results:

| Category | Model | AUC | Default F1 |
| --- | --- | ---: | ---: |
| Best paper-style GNN | Table2 double-layer GAT-LSTM-ATT with AUPRC/F1 threshold | `0.8777` | `0.3457` |
| Best GNN innovation | Table2 double-layer GAT-LSTM-ATT + target encodings | `0.9017` | `0.3675` |
| Best non-GNN innovation | HistGradientBoosting + target encodings | `0.9383` | `0.6131` |

## Early Tabular Baselines

| Model | AUC | Default F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Logistic regression | `0.8790` | `0.1358` | `0.8878` |
| Random forest | `0.9417` | `0.2577` | `0.9416` |
| HistGradientBoosting | `0.9678` | `0.5333` | `0.9847` |

These models do not use graphs.

## Target-Encoding Tabular Models

| Model | AUC | Average precision | Default F1 |
| --- | ---: | ---: | ---: |
| HGB target encoding, leaf 63, iter 500 | `0.9297` | `0.4994` | `0.5082` |
| HGB target encoding, leaf 127, iter 600 | `0.9383` | `0.5968` | `0.6131` |

This was our strongest default-class F1 result.

## Table2-Gated GNN Runs

| Run | AUC | Average precision | Default F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| Fixed threshold `0.5` | `0.8788` | `0.2101` | `0.0000` | `0.9700` |
| AUPRC epoch + validation F1 threshold | `0.8777` | `0.2069` | `0.3457` | `0.9730` |
| Focal loss | `0.8795` | `0.2159` | `0.3436` | `0.9736` |
| Target-encoded GNN, heads 1 | `0.9016` | `0.2558` | `0.3646` | `0.9733` |
| Target-encoded GNN, heads 2 | `0.9017` | `0.2441` | `0.3675` | `0.9737` |

The fixed `0.5` threshold run is important because it shows why thresholding
matters. At `0.5`, the GNN ranked loans well by AUC but predicted no defaults
as positive.

## Why Paper F1 Is Difficult To Compare

The paper reports F1 around `0.8`.

Our weighted and micro F1 can also be around `0.97`, while strict default-class
F1 is much lower. That means the exact F1 convention matters a lot.

Until the official code exposes the precise F1 calculation and thresholding
logic, we should report multiple F1 variants and avoid claiming exact
replication of the paper's F1.

## Result Files

Useful result files:

- `results/baseline_metrics.csv`
- `results/tabular_f1_diagnostic_2009Q1_hgb_target_encoded.csv`
- `results/table2_gnn_run_comparison.csv`
- `results/all_gnn_metrics_summary.csv`
- `paper_notes/table2_gnn_replication_run_20260606.md`
