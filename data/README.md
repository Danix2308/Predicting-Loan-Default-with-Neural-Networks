# Data Folder

Raw and processed Freddie Mac data are not committed to Git.

Reasons:

- the files are large,
- redistribution rights can be limited,
- processed panels can contain loan-level records.

Expected local layout:

```text
data/
|-- raw/
|   |-- originations_data.zip
|   |-- performance_2005_2009.zip
|   `-- performance_2010_2014.zip
|-- processed/
|-- processed_2009Q1_connectors/
|-- processed_table2_2009Q1_zip3_servicermsa/
`-- processed_table2_2009Q1_te_gnn/
```

Use `run_replication.py verify` and `run_replication.py prepare` to rebuild
local processed data.
