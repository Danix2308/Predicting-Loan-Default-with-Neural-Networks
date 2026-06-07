# Start Here

This project is about predicting mortgage loan default.

In plain English, the question is:

> Given what we know about a loan and how it behaved during the last six
> months, can we predict whether it will become seriously delinquent during the
> next year?

The paper we studied answers this with a graph neural network. A graph neural
network is useful when the examples are connected to each other. In this
project, each loan is a node. Loans are connected when they share something
important, such as geographical area or lending company.

## The Main Idea

The model does not only look at one loan by itself. It also asks:

- Are nearby or similar loans getting risky?
- Are loans from the same lender showing similar behavior?
- Did the risk pattern change over the last six months?

The paper's model combines three ideas:

| Part | Plain-English role |
| --- | --- |
| GAT | Looks at neighboring loans and learns which neighbors matter |
| LSTM | Looks across six months and learns how behavior changes over time |
| Attention | Learns which of the six months is most important |

The final output is a probability of default.

## What This Folder Contains

This folder contains:

- code to prepare Freddie Mac loan data,
- code to build graph snapshots,
- simple tabular baselines,
- a paper-style GNN reconstruction,
- experiments where we tried to improve F1,
- notes about what failed or could not be reproduced exactly.

## What To Read Next

Read these in order:

1. `docs/01_data_pipeline.md`
2. `docs/02_graphs_and_snapshots.md`
3. `docs/03_models_plain_english.md`
4. `docs/04_paper_replication.md`
5. `docs/05_innovation_attempts.md`
6. `docs/06_results_summary.md`
7. `docs/07_hardware_limits.md`
8. `docs/08_how_to_run.md`

## Most Important Result

The best completed GNN gave strong ranking performance, with AUC around `0.90`,
but the strict default-class F1 stayed around `0.37`.

The best non-GNN innovation model reached strict default-class F1 around `0.61`.

This means the project became both a replication attempt and a useful
investigation of why exact paper-level F1 was hard to reproduce.
