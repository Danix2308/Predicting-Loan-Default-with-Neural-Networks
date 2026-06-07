# Latest Replication Run

Date: 2026-06-05

## Best Metric Match

The closest AUC match obtained locally is:

- Command family: official-style GAT-LSTM-ATT
- Processed data: `processed_2009Q4_connectors`
- Layer: double area-company
- Area connector: `area_zip3`
- Company connector: `company_servicer_msa`
- Double-layer prediction handling: first layer logits
- Edge cap: `20,000` sampled edges per snapshot
- Epoch checkpoint: `33`
- Result folder:
  `results/official_style_2009Q4_standard_double_h1_first_cap20k_e33`

Metric comparison:

- Local AUC: `0.810580`
- Paper double-layer GAT-LSTM-ATT AUC: `0.812`
- Difference: `-0.001420`
- Local default-class F1: `0.267791`
- Local macro F1: `0.627921`
- Local weighted F1: `0.977277`
- Paper F1: `0.851`

This is a close AUC match but not an F1 match. The paper does not disclose the
F1 thresholding or averaging convention, and none of the local F1 variants
naturally matches the reported `0.851`.

## Strongest Data Reconstruction

A new official-code-style dataset builder was added:

- `src/official_dtimer_dataset.py`
- CLI command: `run_replication.py official-dtimer-data`
- Output folder: `data/processed_2009Q4_dtimer_official`

This follows the historical official graph notebooks more closely by using
`d_timer` labels:

- training filter: `d_timer >= 53`
- test filter: `d_timer >= 59`
- training node count: `148,520`
- training defaults: `7,426`

Those exactly match Appendix A's training node/default counts.

Table 2 check for `processed_2009Q4_dtimer_official`:

- Training nodes: exact match.
- Validation nodes: exact match.
- Test nodes: exact match.
- Area edges: close.
- Company and double-layer edges: still low by about 3-4 million under the
  deterministic local connector/dropout reconstruction.

The d_timer runs did not reproduce the paper AUC locally:

- official-style d_timer cap100k plateaued around validation AUC `0.740`.
- official-style d_timer cap300k was also below the cap100k curve.
- staged GAT -> LSTM -> ATT d_timer cap100k also plateaued around `0.741`.
- positive-class weighted d_timer cap100k rose only to about `0.745` by epoch
  43.

## Interpretation

The closest AUC result is possible only as a checkpoint at epoch 33 on the
standard one-year-ahead local labels. Letting the same standard-label run
continue to 200 epochs overshoots the paper AUC, reaching about `0.877`.

The d_timer reconstruction is stronger for matching the paper's published
dataset counts, but its AUC is too low with the local edge cap and remaining
missing details. The most likely remaining gaps are:

- the unreleased official validation/test split;
- exact handling of `df_train`, `df_test`, `l1`, and `l3` in data cleaning;
- exact F1 convention;
- exact company connector;
- exact GAT hidden/head settings;
- full graph edges on A100-class memory instead of local edge caps.
