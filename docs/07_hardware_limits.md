# Hardware Limits And Failed Runs

The paper used much larger hardware than this local experiment.

The paper reports:

- NVIDIA A100 GPU,
- 40 GB GPU memory,
- full large graph training.

Our local environment used a much smaller PC/GPU setup. PyTorch CUDA worked, but
the graph sizes were the main bottleneck.

## Why The Graph Is Heavy

The paper's double-layer training graph has:

- `297,040` nodes,
- `108,151,460` edges.

That is only one set description. The model also has monthly snapshots and
rolling windows.

In graph neural networks, edge count matters a lot because messages are passed
along edges. More edges means more memory and more computation.

## Practical Compromises

We used:

- smaller samples,
- Table2-sized subsets,
- edge caps such as `100k` edges per snapshot,
- graph dropout,
- validation-selected thresholds,
- shorter exploratory runs when needed.

These choices made the work possible locally, but they also mean the completed
runs are not identical to the paper-scale experiment.

## Runs That Failed Or Did Not Finish

| Attempt | What happened |
| --- | --- |
| Full 2009-2010 processed build | Reached millions of originations/performance rows, then failed during panel construction due to memory pressure |
| 1M all-vintage sample | Failed during panel materialization because of memory pressure |
| First 500k all-vintage attempt | Hit disk-space limits |
| Later 500k all-vintage run | Completed, but GNN default F1 was poor, around `0.137` |
| Larger GNN with hidden `64`, decoder `32`, dropout `0.2` | Exceeded the 4-hour command timeout and was manually stopped before metrics were produced |
| Uncapped full Table2 double graph | Not completed locally; likely too heavy for this PC |

## What This Means

The local results are honest engineering results under hardware limits.

To get closer to the paper, the next serious attempt should run on a larger GPU
machine and avoid aggressive edge caps. Kaggle/Colab-style GPUs may help with
neural training, but the data preparation and graph construction can still be
CPU/RAM/disk bottlenecks.
