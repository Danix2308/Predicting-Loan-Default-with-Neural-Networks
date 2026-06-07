# Official Code Comparison

Date: 2026-06-03

Official repository: https://github.com/Banking-Analytics-Lab/GAT-LSTM-ATT.git

Local clone: `official_code/GAT-LSTM-ATT`

Official commit inspected: `afe696eeaa4948142153bd522febeb47fc1c995c`

Generated notebook extracts: `official_code_extracted/`

Local prior implementation compared against: `run_replication.py` and `src/dymgnn_experiment.py`

## Extraction

The official repository is notebook-based. I extracted each notebook into a separate generated Python file so the official code is easier to inspect without mixing it with the local replication scripts:

- `official_code_extracted/Data Processing_Data_Prep.py`
- `official_code_extracted/Data Processing_Data_Clean.py`
- `official_code_extracted/Network Construction_Graph_Train.py`
- `official_code_extracted/Network Construction_Graph_Test.py`
- `official_code_extracted/Models_GAT_LSTM_ATT.py`
- the seven other GAT/GCN + LSTM/GRU model variants
- `official_code_extracted/notebook_index.csv`

These extracted files are for analysis only. They should not be treated as cleaned source code.

## Important Finding

The public official code is not fully executable as-is. It contains useful methodology, but several notebooks depend on variables that are not defined in the notebook and several model hyperparameters are literal placeholders.

Examples:

- Data prep references `file_name_origdata_csv`, `file_name_MP_csv`, `f`, `mergedDf`, `l1`, `year`, and `quarter`.
- Data cleaning references `df`, `df_mp`, `ll`, `df_train`, and `df_test`.
- Graph construction references `df_temp`, `G_area`, `G_comp`, and `s`.
- Model notebooks use placeholders like `--` for hidden dimensions, periods, epochs, and learning-rate inputs.
- Attention model notebooks use `H_accum` and `probs` but do not define them in the public notebook.
- The inspected GAT-LSTM-ATT notebook trains on `y_train.csv`; it does not include a clean test prediction/evaluation cell.

So the official repo helps correct the architecture and pipeline, but it is not a complete one-command reproduction package.

## What Their Code Does

### Data Processing

Their notebooks start from origination and monthly performance CSV files, not directly from the raw Freddie Mac ZIP files. They clean the Freddie Mac fields into the paper's node features:

- `fico`
- `if_fthb`
- `mi_pct`
- `cnt_units`
- `if_prim_res`
- `dti`
- `ltv`
- `if_corr`
- `if_sf`
- `if_purc`
- `cnt_borr`
- `if_sc`
- `current_upb`
- `if_delq_sts`
- `mths_remng`
- `current_int_rt`

The paper text states outliers are capped at the 1st and 99th percentiles, missing values are median-imputed, and numerical features are min-max scaled. The public code shows the field cleaning and train/test CSV outputs, but the explicit scaler object is not visible in the extracted code.

### Split

The paper text remains clearer than the GitHub notebooks here:

- Origination vintages: 2009 and 2010.
- Training behavior period: January 2012 to June 2013.
- Testing behavior period: July 2013 to December 2013.
- Rolling six-month windows.
- 13 training windows.
- 1 test window.
- The paper also reports a validation set, but the public notebooks do not clearly show how that validation set is carved out.

### Graph Construction

Their graph construction is close to the paper:

- Area layer: connect loans when the first two ZIP digits match.
- Company layer: connect loans when provider/lender matches.
- Double layer: combine area and company layers with twin-node interlayer edges.
- For each snapshot, randomly isolate 50 percent of nodes by removing edges incident to sampled nodes.
- Use NetworkX graphs and then convert to PyTorch Geometric with `from_networkx`.

The official graph notebooks write `G_area.gpickle`, `G_comp.gpickle`, `G_area_test.gpickle`, and `G_comp_test.gpickle`.

### Model Construction

This is the biggest correction to our local implementation.

Their GAT-LSTM model does not use a normal `nn.LSTM` after a GAT layer. Instead, it manually builds graph-recurrent LSTM gates:

- input gate: `X @ W_i + GATConv(H, edge_index) + b_i`
- forget gate: `X @ W_f + GATConv(H, edge_index) + b_f`
- cell candidate: `X @ W_c + GATConv(H, edge_index) + b_c`
- output gate: `X @ W_o + GATConv(H, edge_index) + b_o`

So graph convolution is inside the recurrent cell, applied to the hidden state at each time step. That is materially different from the local script, which used:

1. GATConv on each monthly snapshot.
2. A standard PyTorch LSTM over the resulting six embeddings.
3. A learned soft attention over the LSTM outputs.
4. A decoder.

Our version captured the high-level idea, but not the exact graph-recurrent cell design.

## Main Differences From Our Code

1. Exact architecture

Their code implements custom graph-LSTM and graph-GRU cells. Our local code used a simpler staged design: GAT embeddings first, then `nn.LSTM`. This is the largest methodological mismatch.

2. Official attention implementation is incomplete in the public notebook

Their attention notebooks show weighted accumulation with `probs[period] * H`, but `probs` and `H_accum` are not defined in the public code. Our local attention is runnable and explicit, but it may not match their hidden implementation.

3. Data source and cleaning workflow

Their notebooks assume already-loaded CSV variables and intermediate dataframes. Our code streams the raw Freddie Mac ZIP files and creates the cleaned datasets reproducibly. This part of our work is more executable, but it is not exactly their notebook workflow.

4. Validation handling

The paper reports validation data, but the public code does not make the validation split transparent. Our code used `train_13` as validation and trained on `train_01` through `train_12`. That is a reasonable local choice, but it is not confirmed as their exact split.

5. Full scale

The paper uses full paper-scale graph sizes, including 148,520 training nodes in the first training graph and much larger double-layer graphs. Our latest run used a 10,000-loan local sample, so the numbers can be directionally useful but are not full-scale replication.

6. Double-layer treatment

Their paper defines a supra-adjacency multilayer graph. The public model notebooks only show single `G_area.gpickle` loading in the inspected GAT-LSTM-ATT notebook, so the exact public-code handling of double-layer prediction is not visible there. Our code duplicated node copies and averaged the two layer-copy probabilities back to loan level. That is documented, but not confirmed as their exact method.

7. Metrics

The paper reports AUC and F1 with bootstrap confidence intervals over the test set. The public model notebook imports `AUROC` and `F1Score`, but the inspected notebook only prints training accuracy and does not show the final evaluation code. Our code reports AUC, average precision, multiple F1 variants, and bootstrap intervals, but the exact F1 convention remains unresolved from the public code.

## What We Got Right

- Correct paper and dataset target.
- Correct 2009/2010 origination vintages.
- Correct six-month rolling behavior windows.
- Correct one-year-ahead 90+ delinquency target.
- Correct area/company graph idea.
- Correct first-two-ZIP area relation.
- Correct lender/provider relation.
- Correct 50 percent graph-node isolation idea.
- Correct use of PyTorch Geometric.
- Correct broad model family: GAT + LSTM + temporal attention + decoder.
- Produced runnable local scripts and durable CSV/PNG outputs.

## What We Got Wrong Or Overstated

- I described the local neural model as "the paper's best architecture" too confidently.
- The local model is not the same graph-recurrent cell as their official code.
- I did not find and inspect the official repository early enough.
- I treated AUC closeness as too encouraging before confirming architecture.
- The local F1 comparison is still uncertain because the paper/public code does not expose the exact F1 thresholding convention.
- The local validation split is an adaptation, not confirmed official methodology.

## Rating

For exact paper replication, I rank my prior work 5/10.

Reason: the local project is useful and runnable, and it got the data windowing, features, labels, graph idea, dropout idea, and broad GAT-LSTM-ATT direction mostly right. But the neural architecture is materially different from the official code, the run is sample-scale rather than paper-scale, and the exact validation/evaluation pipeline is still not fully recovered from the public repo.

As a practical research scaffold, it is closer to 7/10. As an exact replication, 5/10 is the honest score.

## Next Closest Step

The next serious improvement is to replace `GATLSTMAttention` in `src/dymgnn_experiment.py` with a custom GAT-LSTM cell matching the official equations and code structure:

- initialize `H` and `C`
- compute LSTM gates using `X @ W_* + GATConv(H, edge_index) + b_*`
- implement the attention accumulation explicitly
- keep our reproducible data loader, because the official notebooks do not provide a complete executable data pipeline
