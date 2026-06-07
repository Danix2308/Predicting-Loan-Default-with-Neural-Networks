# Method Mapping

## Paper Target

The paper predicts one-year-ahead mortgage default using Freddie Mac Single-Family Loan-Level data. Default is defined as being 90 days or more in arrears over the next 12 months.

## Data Window

- Origination vintages: 2009 and 2010.
- Training behaviour months: January 2012 through June 2013.
- Test behaviour months: July 2013 through December 2013.
- Rolling windows: six monthly snapshots per window.
- Training windows: 13 starts from January 2012 through January 2013.
- Test window: July 2013 through December 2013.

## Feature Mapping

Paper feature | Raw source | Local field
--- | --- | ---
FICO | origination `fico` | `fico`
First-time home buyer | origination `flag_fthb` | `if_fthb`
Mortgage insurance percentage | origination `mi_pct` | `mi_pct`
Number of units | origination `cnt_units` | `cnt_units`
Primary residence | origination `occpy_sts == P` | `if_prim_res`
Debt-to-income ratio | origination `dti` | `dti`
Loan-to-value ratio | origination `ltv` | `ltv`
Correspondent involved | origination `channel == C` | `if_corr`
Single-family home | origination `prop_type == SF` | `if_sf`
Purchase mortgage | origination `loan_purpose == P` | `if_purc`
Number of borrowers | origination `cnt_borr` | `cnt_borr`
Super-conforming | origination `super_conforming_flag == Y` | `if_sc`
Current UPB | performance `current_upb` | `current_upb_mean`
30-89 day arrears | performance `delq_sts in {1, 2}` | `if_delq_sts_max`
Months remaining | performance `mths_remng` | `mths_remng_mean`
Current interest rate | performance `current_int_rt` | `current_int_rt_mean`

## Graph Mapping

The paper constructs area and company layers:

- Area layer: loans are connected when the first two ZIP code digits match.
- Company layer: loans are connected when seller/provider matches.
- Double layer: area and company layers with cross-layer twin edges.
- Graph dropout: 50% of loans are randomly isolated in each snapshot.

The local preprocessing still computes graph summary counts without writing full edge lists to disk. The neural experiment materializes the edges in memory for the processed sample and uses deterministic 50% graph-node isolation per snapshot.

For double-layer predictions, the local experiment trains on duplicated layer-copy labels and reports loan-level probabilities as the mean of the two layer-copy probabilities. This is a documented implementation choice because the paper defines the supra-graph but does not clearly state whether final reported double-layer test scores are computed over loan nodes or layer-copy nodes.

## Local Reproduction Boundary

The local run now reproduces the raw-data preparation, paper-style labels, graph summaries, non-GNN baseline comparison, and the paper's best dynamic architecture, GAT-LSTM-ATT, on area, company, and double-layer sample graphs.

Current adaptations:

- The paper reports a validation set but does not state the validation dates. The local run holds out `train_13` for validation and trains on `train_01` through `train_12`.
- The local neural run uses the currently processed 10,000-loan sample, not the full paper-scale dataset.
- The full paper grid across GCN/GAT, LSTM/GRU, with/without attention has not yet been run locally.
- Section 4.3 reports F1 but does not define whether it is default-class, macro, weighted, micro, or another thresholding convention. The local output reports all common variants.

## Metric Mapping

The paper states that AUC and F1 are used because the classes are imbalanced and that 95% confidence intervals are obtained from bootstrap over the test set. It does not define the F1 averaging mode.

The local GNN output therefore includes:

- `f1_default`: F1 for defaulted loans only.
- `f1_nondefault`: F1 for non-default loans only.
- `f1_macro`: unweighted mean of default and non-default F1.
- `f1_micro`: accuracy-equivalent F1 in this binary single-label setup.
- `f1_weighted`: support-weighted F1.
- matching `*_at_0_5` variants using a fixed 0.5 probability threshold.

The default reported prediction threshold is selected on the local validation window to maximize default-class F1. This makes default detection visible, but it may differ from the paper's unstated F1 thresholding convention.

## Preprocessing Mapping

For the GNN path, numerical node features now follow the paper more closely:

- 1st/99th percentile caps are fitted on training windows only.
- Median imputation is fitted on training windows only.
- Min-max scaling is fitted on training windows only.
