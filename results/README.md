# Results Folder

This folder contains metric summaries, comparison tables, and some large local
run outputs.

For a future GitHub repository, commit only the small summary files needed to
understand the project. Do not commit raw probabilities for every loan unless
there is a specific reason.

Recommended files to keep:

- `baseline_metrics.csv`
- `tabular_f1_diagnostic_2009Q1_hgb_target_encoded.csv`
- `table2_gnn_run_comparison.csv`
- `all_gnn_metrics_summary.csv`
- `data_download_manifest.csv`
- `dataset_verification_against_paper.csv`

Files that may be too large or too detailed for Git:

- `*probabilities*.csv`
- per-run output folders,
- large figures,
- temporary logs.

The summary interpretation is in `../docs/06_results_summary.md`.
