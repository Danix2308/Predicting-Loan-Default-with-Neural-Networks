# How To Run

Run commands from the project root:

```powershell
cd "C:\Users\Daniel\Downloads\test - For research and project building automatisation\project\side_work\dymgnn_freddie_replication"
```

Use the local PyTorch environment:

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py --help
```

## 1. Verify Raw Data

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py verify --hash
```

This checks the required raw ZIP files.

## 2. Prepare A Small Smoke Dataset

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py prepare `
  --sample-loans 10000 `
  --chunksize 250000 `
  --random-state 7
```

This is useful to confirm that the pipeline works.

## 3. Run Simple Baselines

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py baselines --random-state 7
```

This runs non-GNN models.

## 4. Build A Table2-Sized Subset

Example:

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py table2-subset `
  --source-subdir processed_2009Q1_connectors `
  --output-subdir processed_table2_2009Q1_zip3_servicermsa `
  --random-state 7
```

This creates a processed folder with train/validation/test node counts close to
paper Table 2. The connector columns, such as `area_zip3` and
`company_servicer_msa`, are selected later when checking or training the graph.

## 5. Check Graph Counts Against Paper Table 2

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py table2-check `
  --processed-subdir processed_table2_2009Q1_zip3_servicermsa `
  --area-key area_zip3 `
  --company-key company_servicer_msa `
  --graph-dropout 0.5 `
  --random-state 7
```

## 6. Run The Most Faithful Local GNN

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py official-style `
  --layers double `
  --processed-subdir processed_table2_2009Q1_zip3_servicermsa `
  --area-key area_zip3 `
  --company-key company_servicer_msa `
  --epochs 200 `
  --early-stop 50 `
  --graph-dropout 0.5 `
  --max-edges-per-snapshot 100000 `
  --double-handling first `
  --selection-metric auprc `
  --threshold-metric f1 `
  --run-tag table2_2009Q1_double_h1_first_cap100k_auprc_f1threshold
```

## 7. Run A GNN Innovation Attempt

Use the target-encoded processed folder if it has already been prepared:

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py official-style `
  --layers double `
  --processed-subdir processed_table2_2009Q1_te_gnn `
  --area-key area_zip3 `
  --company-key company_servicer_msa `
  --epochs 200 `
  --early-stop 50 `
  --graph-dropout 0.5 `
  --max-edges-per-snapshot 100000 `
  --double-handling first `
  --selection-metric f1 `
  --threshold-metric f1 `
  --heads 2 `
  --run-tag table2_2009Q1_te_double_h2_cap100k_f1
```

## 8. What Not To Run On A Small PC

Avoid this unless you have a lot of RAM, disk, and time:

```powershell
.\.venv-torch\Scripts\python.exe run_replication.py prepare --sample-loans 0
```

That asks for the full 2009-2010 processing path and previously failed locally
during the heavy panel-building stage.
