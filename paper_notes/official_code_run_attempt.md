# Official Code Run Attempt

Date: 2026-06-03

Official repo inspected: `official_code/GAT-LSTM-ATT`

Official commit inspected: `afe696eeaa4948142153bd522febeb47fc1c995c`

## Direct Official Code Attempt

The public notebooks could not be run directly.

Commands attempted:

```powershell
.\.venv-torch\Scripts\python.exe -m jupyter --version
.\.venv-torch\Scripts\python.exe -m py_compile "official_code_extracted\Models_GAT_LSTM_ATT.py"
.\.venv-torch\Scripts\python.exe "official_code_extracted\Data Processing_Data_Prep.py"
.\.venv-torch\Scripts\python.exe "official_code_extracted\Network Construction_Graph_Train.py"
```

Observed blockers:

- Jupyter is not installed in the project venv.
- The extracted model notebook is invalid as normal Python because it contains notebook shell lines such as `!pip install ...`.
- The model notebooks contain placeholder hyperparameters written as `--`.
- The attention notebooks reference `H_accum` and `probs` without defining them.
- The data prep notebook references missing variables such as `file_name_origdata_csv`, `file_name_MP_csv`, `f`, `mergedDf`, and `l1`.
- The graph construction notebook expects intermediate files such as `df_orig_tr_sc.csv`, plus variables such as `df_temp`, `G_area`, `G_comp`, and `s`.

Conclusion: the public official repo is useful as architecture evidence, but it is not a complete executable reproduction package.

## Executable Official-Style Reconstruction

I created a separate executable reconstruction instead of overwriting the earlier local model:

- Code: `src/official_style_experiment.py`
- CLI command: `run_replication.py official-style`
- Outputs: `results/official_style/`
- Figures: `results/figures/official_style_gat_lstm_att_*.png`

The important architecture change is that the LSTM gates now contain graph convolution, following the official notebook:

- input gate: `X @ W_i + GATConv(H, edge_index) + b_i`
- forget gate: `X @ W_f + GATConv(H, edge_index) + b_f`
- candidate cell: `X @ W_c + GATConv(H, edge_index) + b_c`
- output gate: `X @ W_o + GATConv(H, edge_index) + b_o`

I used the paper LSTM equation `H = O * tanh(C)`. The public notebook computes the output gate but does not assign the updated hidden state, so this is a necessary reconstruction choice.

Command run:

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py official-style --layers area company double --epochs 200 --early-stop 50 --bootstrap-samples 300
```

## Results

The run used the current 10,000-loan processed sample, not the full paper-scale graph.

Layer | Local AUC | Paper AUC | AUC diff | Default F1 | Weighted F1 | Paper F1 | Best epoch | Runtime seconds
--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:
Area | 0.8593 | 0.810 | +0.0493 | 0.1272 | 0.9679 | 0.849 | 198 | 243.7
Company | 0.8200 | 0.808 | +0.0120 | 0.1548 | 0.9540 | 0.846 | 198 | 2806.4
Double | 0.5159 | 0.812 | -0.2961 | 0.0401 | 0.7638 | 0.851 | 1 | 2481.6

Interpretation:

- Area and company AUC are close to, or above, the paper's reported AUC on the local sample.
- Double-layer performance is not close. The validation AUC peaked at epoch 1 and early-stopped at epoch 51; this suggests the reconstructed double-layer handling or validation/early-stop logic is still not faithful to the paper.
- The paper's reported F1 is still not directly matched by default-class F1. Weighted F1 is numerically much closer, but the paper does not state the exact F1 averaging or thresholding convention.

## Why This Still Is Not The Same As The Paper

- The official public notebooks omit setup variables, intermediate files, and hyperparameter values.
- The current run is sample-scale, not the full 148,520 training-node paper graph.
- The validation split is still our local `train_13` holdout; the public official code does not expose the validation split.
- The public attention code is incomplete, so I used a global learned six-timestamp softmax matching its scalar `probs[period]` usage.
- The exact double-layer final prediction method is not visible in the inspected official notebook.
- The exact F1 convention remains unresolved.

## Bottom Line

I could not run their public code directly to reproduce the paper. I did run a closer official-style reconstruction. It gets close AUC for area and company on the local sample, but it does not reproduce the double-layer paper result.
