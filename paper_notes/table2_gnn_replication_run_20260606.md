# Table 2 GNN Replication Run

Date: 2026-06-06

## What Changed After Re-reading The Paper Images

The new images changed the replication target in three ways:

- Table 2 must be treated as the dataset/graph gate before trusting F1.
- The paper's `F1 ~= 0.8` should not be read as default-class F1. With roughly
  2% default prevalence, default-class F1 near 0.8 would require extremely high
  precision and recall. Our fixed-threshold GNN predicted no defaults, while
  weighted/micro F1 was already above 0.97.
- The Table 2 edge counts imply the 50% graph node-isolation step is included in
  the reported edge density. Without that step, the local edge counts are far
  too large.

## New Artifacts

- `src/table2_subset.py`
- `data/processed_table2_500k_zip3_servicermsa`
- `data/processed_table2_2009Q1_zip3_servicermsa`
- `data/processed_table2_2009Q1_te_gnn`
- `results/table2_graph_check_processed_table2_500k_zip3_servicermsa.csv`
- `results/table2_graph_check_processed_table2_2009Q1_zip3_servicermsa.csv`
- `results/table2_gnn_run_comparison.csv`

## Table 2 Gate

The 2009Q1-derived Table2 subset exactly matched the Table 2 node counts:

- Training: 148,520
- Validation: 82,180
- Test: 96,490

Using `area_zip3`, `company_servicer_msa`, and 50% graph dropout, edge counts
were close but not exact:

- Training double edges: 102,327,474 vs paper 108,151,460
- Validation double edges: 31,312,962 vs paper 32,625,866
- Test double edges: 43,469,308 vs paper 45,358,308

This is the closest graph-density match so far. The limitation is that this
source is 2009Q1-derived, while the paper text says 2009 and 2010.

## GNN Results

Best completed default-class F1 run:

- Run: `official_style_table2_2009Q1_te_double_h2_h64_d32_drop02_cap100k_f1`
- Note: despite the run tag, hidden/decoder capacity did not propagate in this
  run; only `heads=2` changed. This was fixed afterward, but the true larger
  hidden-width run exceeded the 4-hour command timeout.
- AUC: 0.901687
- Average precision: 0.244098
- Default F1: 0.367495
- Macro F1: 0.676802
- Micro F1: 0.972816
- Weighted F1: 0.973710

Best completed paper-faithful feature run without target encodings:

- Run: `official_style_table2_2009Q1_double_h1_first_cap100k_auprc_f1threshold`
- AUC: 0.877674
- Average precision: 0.206944
- Default F1: 0.345655
- Macro F1: 0.665752
- Micro F1: 0.972298
- Weighted F1: 0.973018

## Interpretation

The GNN can exceed 0.8 on aggregate F1 variants, but not on default-class F1.
The paper's table therefore appears to report an aggregate or torchmetrics-style
F1, not the minority/default-class F1 we care about for default detection.

The honest default-F1 ceiling from these GNN runs is currently about 0.37. The
train-only target encoding innovation improves AUC and default-F1 slightly, but
it does not close the gap to 0.8 default-F1.

## Remaining Mismatches

- The exact official validation/test loan split is still not exposed in the
  public repository.
- The closest graph-density set is 2009Q1-derived, not full 2009-2010.
- Full uncapped Table2 double-layer graphs are too large for this PC with the
  current eager edge construction.
- A true larger-hidden-channel run needs either a much smaller edge cap, GPU, or
  a lazy/minibatched graph implementation.
