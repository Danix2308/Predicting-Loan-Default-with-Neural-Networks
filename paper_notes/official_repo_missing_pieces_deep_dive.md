# Official Repo Missing Pieces Deep Dive

Date: 2026-06-05

This note records the second pass through `official_code/GAT-LSTM-ATT`, including
commit history. The key correction is that the current HEAD is not the full
story: important double-layer graph code existed in older commits and was later
removed from the current checkout.

## Current HEAD Problem

Current HEAD: `afe696eeaa4948142153bd522febeb47fc1c995c`

The current notebooks and extracted Python files are not directly executable:

- Data prep uses missing variables such as `file_name_origdata_csv`,
  `file_name_MP_csv`, `f`, `mergedDf`, `l1`, `df_train`, and `df_test`.
- Graph notebooks use missing variables such as `df_temp`, `G_area`, `G_comp`,
  and `s`.
- Current model notebooks contain literal placeholders written as `--`.
- Current extracted `Models_GAT_LSTM_ATT.py` does not initialize `H`, computes
  the output gate without updating `H`, and references undefined `H_accum` and
  `probs`.

## Recovered Historical Double-Layer Construction

Historical network commit inspected:
`e4a654ac1b96bfc0561baca74eb498ea3d17c7b3`

The old `Network Construction/Graph_Train.ipynb` and
`Network Construction/Graph_Test.ipynb` contain the missing double-layer logic.

Training graph:

- Uses `df_orig_tr_sc.csv`.
- Keeps loans with `d_timer >= 53`.
- Builds `area.csv` from same geographical `area`.
- Builds `comp.csv` from same lending `provider`.
- Creates a duplicate copy of every node:
  - `uni = set(df["id"].unique())`
  - `shft = max(uni) - min(uni) + 1`
  - duplicate node ids become `id + shft`
- Writes duplicated node table as `df_orig_tr_sc_double.csv`.
- Builds cross-layer twin edges both directions:
  - `[i, i + shft]`
  - `[i + shft, i]`
- Builds the supra edge table as:
  - `area` on first layer
  - `comp + shft` on second layer
  - twin edges between layers
- Writes `G_areacomp.gpickle`.
- Writes `y_train.csv` from the original first-layer loan rows only:
  `df_orig[df_orig["d_timer"] >= 53]["default"]`.

Test graph:

- Uses `df_orig_te_sc.csv`.
- Keeps loans with `d_timer >= 59`.
- Repeats the same duplication and twin-edge process.
- Writes `df_orig_te_sc_double.csv`.
- Writes `G_areacomp_test.gpickle`.
- Writes `y_test.csv` from the original first-layer loan rows only:
  `df_orig[df_orig["d_timer"] >= 59]["default"]`.

This is stronger evidence than the paper text alone. "Double layer" means two
copies of each loan node: one copy in the area layer, one copy in the company
layer, connected by twin edges.

## Recovered Historical Model Pieces

Historical model commit inspected:
`23aed8fcf1f29cb6e7c7e27807c8aff9fe19125b`

The older `Models/GAT_LSTM_ATT.ipynb` is more complete than the current extracted
file:

- It initializes hidden state `H` and cell state `C` to zeros.
- It updates `H = O * tanh(C)` in the LSTM cell.
- It defines global six-period attention:
  - learnable vector `_attention` with length `periods`
  - `probs = softmax(_attention)`
  - `H_accum = sum(probs[period] * H_period)`
- It sets:
  - `node_features = 16`
  - `periods = 6`
  - `optimizer = Adam`
  - `learning_rate = 0.001`
  - training loops: `for w in range(13)` and `for s in range(6)`
- Test evaluation reads `y_test.csv`, uses six test snapshots, and reports AUC,
  F1, and BCE error.

Still missing after combining the public repo, historical commits, and the
local ScienceDirect PDF:

- GAT `heads`.
- exact validation split.
- exact F1 averaging / thresholding convention.
- exact object creation for `data1` through `data18` and `data19_test` through
  `data24_test`.

The local PDF confirms:

- decoder: Dense `(20, 10)` -> ReLU -> Dropout `p = 0.5` -> Dense `(10, 1)`
  -> Sigmoid, from Fig. 5. Because this decoder consumes `H_att`, this is
  strong evidence that the final recurrent/attention embedding dimension is
  `20`.
- training hyperparameters from Appendix C:

- epochs: 200
- early stop: 50
- learning rate: 0.001
- optimizer: Adam
- compute: NVIDIA A100, 40 GB GPU memory

It still does not give the missing GAT head count.

## ScienceDirect Page Check

ScienceDirect article page checked:
`https://www.sciencedirect.com/science/article/pii/S0377221724007288#article`

Result:

- The browser-accessible page confirms the article title, journal issue, DOI,
  open-access status, highlights, keywords, and abstract.
- It did not expose additional implementation details, supplementary material,
  hidden hyperparameter tables, validation dates, GAT head count, or double-layer
  label alignment.
- The direct ScienceDirect PDF endpoint was blocked with a Cloudflare/403 HTML
  response in command-line access, so it did not provide a separate PDF beyond
  the PDF already available locally and through the open paper source.

Conclusion: ScienceDirect did not add new replication details beyond the paper
PDF/source already extracted into `paper_notes`.

## Local PDF Check

Local PDF checked:
`C:\Users\Daniel\Downloads\1-s2.0-S0377221724007288-main.pdf`

Artifacts produced:

- `paper_notes/sciencedirect_pdf_text_extracted.txt`
- `paper_notes/sd_page-06.png`
- `paper_notes/sd_page-07.png`

Additional confirmations from the local PDF:

- Fig. 5 confirms the decoder architecture as Dense `(20, 10)`, ReLU,
  Dropout `p = 0.5`, Dense `(10, 1)`, and Sigmoid.
- Table 2 reports graph sizes:
  - Training: area/company `148,520` nodes; double-layer `297,040` nodes.
  - Validation: area/company `82,180` nodes; double-layer `164,360` nodes.
  - Test: area/company `96,490` nodes; double-layer `192,980` nodes.
- Section 4.2 confirms:
  - loans originated in 2009 and 2010;
  - training behavior from January 2012 to June 2013;
  - holdout testing behavior from July 2013 to December 2013;
  - 13 rolling training windows and one test window;
  - six monthly snapshots per window;
  - 50% random node isolation per snapshot.

This narrows the missing replication details, but does not solve the remaining
public-code gaps around GAT heads, recurrent hidden dimension, validation split,
F1 thresholding, and double-layer label/prediction alignment.

## Full Table And Appendix Pass

Checked all paper tables and appendix tables/figures in the local PDF:

- Table 1: node feature definitions.
- Table 2: training, validation, and test graph node/edge counts for area,
  company, and double-layer area-company networks.
- Table 3: static GCN/GAT baseline AUC and F1.
- Table 4: LR, XGB, and DNN baseline AUC and F1.
- Tables 5 and 6: dynamic model results on single-layer area and company
  networks.
- Table 7: dynamic model results on the double-layer area-company network.
- Tables 8 and 9: runtime for GNN-RNN and GNN-RNN-ATT models.
- Table A.1: descriptive statistics for non-binary node features.
- Table A.2: frequency counts for binary node features.
- Fig. B.1: DNN baseline architecture only.
- Table C.1: epochs, early stop, learning rate, and optimizer.
- Table C.2: compute resources.

No table or appendix figure gives the GAT head count, validation split
definition, F1 thresholding convention, random seed, or double-layer
label/prediction alignment.

## Most Important Missing Pieces For Replication

1. Full snapshot generation is not scripted.

   The official model expects `data1` through `data18` for the 13 rolling
   training windows of six months each. The graph notebooks create one graph at
   a time based on variable `s`; they do not show the loop that names or stores
   all PyG snapshot objects.

2. The validation set is not exposed.

   The paper reports validation usage and early stopping, but the repo does not
   show which months or loans form validation. Our local use of `train_13` is a
   reasonable reconstruction, not proven official behavior.

3. Double-layer label and prediction handling is ambiguous.

   Historical graph code writes `y_train.csv` and `y_test.csv` from original
   first-layer loan rows, not duplicated rows. But the double-layer graph has
   twice as many nodes. The public model code does not show the final adjustment
   needed to align labels and predictions for `G_areacomp`.

4. Architecture capacity is partially absent.

   The code architecture is clear, but important numeric hyperparameters are
   placeholders. The paper appendix does not fill them in. Our `20 -> 10 -> 1`
   decoder and `heads=1` are reconstruction choices, not repo-confirmed facts.

5. The current HEAD removed useful older cells.

   A correct repo analysis needs commit history. Reading only the current
   notebooks makes the double-layer construction look missing; it is missing
   only from HEAD, not from the historical repo.

## Implication For Our Local Work

Our earlier simple baseline was too far from the method. The later runnable
`official-style` reconstruction is much closer for area and company graphs, but
the double-layer result remains low-confidence because the public repo does not
show how they aligned duplicated double-layer nodes with single loan-level
labels and final test probabilities.
