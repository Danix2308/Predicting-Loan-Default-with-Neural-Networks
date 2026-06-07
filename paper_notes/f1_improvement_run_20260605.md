# F1 Improvement Run

Date: 2026-06-05

Goal: use the two supplied papers to improve the default prediction F1 for the
Freddie Mac GAT-LSTM-ATT replication.

## Papers Used

Local PDFs:

- `1402.1892v2.pdf`: Thresholding Classifiers to Maximize F1 Score.
- `s40537-023-00738-z.pdf`: Threshold Optimization and Random Undersampling for
  Imbalanced Credit Card Data.

Main takeaways applied:

- F1 is threshold-dependent; a fixed `0.5` threshold is not a neutral choice for
  rare positive labels.
- For calibrated probabilities, the F1-optimal threshold is related to half of
  the best achievable F1, but empirical threshold search is still recommended
  when probabilities are not calibrated.
- Threshold optimization can target F-measure, MCC, G-mean, precision, or a
  positive-prior threshold.
- Random undersampling is a useful comparator for severe class imbalance, but
  graph nodes should remain available for message passing; only the loss terms
  were undersampled locally.

## Code Changes

Updated `src/official_style_experiment.py` and `run_replication.py`.

New official-style options:

- `--selection-metric`: choose best epoch by `auc`, `auprc`, `f1`, `precision`,
  `recall`, `mcc`, `gmean`, or `loss`.
- `--threshold-metric`: choose final validation threshold by `f1`, `precision`,
  `recall`, `mcc`, `gmean`, `prior`, or `fixed_0_5`.
- `--threshold-constraint`: optional Leevy-style `TPR >= TNR` constraint.
- `--negative-sample-ratio`: loss-level random undersampling of negatives.
- `--loss-name`: `bce`, `pos_weight`, `focal`, or `class_balanced`.

The original AUC-selected BCE path remains available by default.

## Results

Summary CSV:

- `results/f1_improvement_experiment_summary.csv`

Best default-class F1 achieved:

- Run: `official_style_f1select_rus3_2009Q4_standard_double_h1_first_cap20k`
- AUC: `0.877345`
- Average precision: `0.181295`
- Default F1: `0.327361`
- Oracle best test F1 over all test thresholds: `0.330687`
- Macro F1: `0.658338`
- Weighted F1: `0.979414`

Comparison against old closest-AUC run:

- Old closest-AUC default F1: `0.267791`
- New best default F1: `0.327361`
- Absolute improvement: `+0.059570`
- Relative improvement: about `+22.2%`

## Interpretation

The F1-oriented changes improved true default-class F1, but they did not get
near the paper's reported `0.851` if that number is interpreted as default-class
binary F1. The oracle test-threshold ceiling of the best run is only `0.330687`,
so thresholding alone cannot bridge the gap.

This strongly suggests at least one of the following:

- the paper's F1 is not default-class binary F1;
- the public paper/repo omits a crucial data split, label, or prediction
  aggregation detail;
- the full 2009-2010 graph and uncapped A100-scale edge set materially changes
  the learned ranking;
- the paper may be using a weighted/micro/other F1 convention.

The d_timer/Appendix-count branch was tested too, but its best F1 run was worse:

- Run: `official_style_f1select_rus3_2009Q4_dtimer_double_h1_first_cap20k`
- AUC: `0.733000`
- Default F1: `0.195281`
- Weighted F1: `0.875939`

That branch is closer to the paper's node/default counts, but not closer on
default-class F1.
