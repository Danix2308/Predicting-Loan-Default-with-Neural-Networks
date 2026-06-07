# Innovation And Reconstruction Attempts

This project did not only try to copy the paper. When exact replication was
blocked by missing details or local hardware limits, we tried controlled
adaptations.

## Why We Tried Innovations

The paper-level F1 was hard to reproduce because:

- default labels are highly imbalanced,
- the public official code is incomplete,
- the paper does not fully define the F1 convention,
- the exact graph connector construction is partly ambiguous,
- the full graph is too large for the local PC.

So we separated our work into:

| Category | Meaning |
| --- | --- |
| Paper-faithful choices | Directly supported by the paper or official repo |
| Reconstruction choices | Reasonable guesses needed because details were missing |
| Innovation choices | New ideas tested to improve F1 |

## Paper-Faithful Choices

- Six monthly snapshots.
- Twelve-month default horizon.
- Area graph.
- Company graph.
- Double-layer area-company graph.
- Twin edges between loan copies in the double-layer graph.
- 50% graph dropout.
- GAT-LSTM-ATT style architecture.
- Adam optimizer with learning rate `0.001`.

## Reconstruction Choices

These were necessary because the paper/code did not expose every detail:

| Choice | Why it was used |
| --- | --- |
| `zip3` geography | More granular and useful than overly broad geography |
| `servicer_msa` / provider variants | To search for company connectors closer to paper Table 2 edge counts |
| Table2-sized subset | To match paper train/validation/test node counts |
| First-layer double handling | To align duplicated double-layer nodes with one loan-level label |
| Edge cap such as `100k` | To make large graph training possible locally |
| Validation F1 threshold | Fixed `0.5` threshold predicted almost no defaults |

## Innovation Choices

These are not pure replication, but they are important to document.

| Innovation | Purpose |
| --- | --- |
| Target encoding | Add smoothed train-only risk estimates for ZIP/company/provider groups |
| Focal loss | Force the neural network to focus more on rare defaults |
| Random undersampling | Reduce non-default dominance during training |
| Larger sample attempts | Increase default count by using more 2009-2010 loans |
| Larger hidden dimensions / more heads | Increase GNN capacity |
| Alternative connector search | Try different graph-building definitions |

## Best Innovation Result

The strongest strict default-class F1 came from a non-GNN model:

| Model | AUC | Default F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| HistGradientBoosting + train-only target encoding | `0.9383` | `0.6131` | `0.6789` | `0.5589` |

This result is valuable, but it should not be described as the paper model. It
is an innovation baseline.

## Best GNN Innovation Result

The best completed GNN innovation used target-encoding features inside the
Table2 double-layer GNN:

| Model | AUC | Default F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Table2 double-layer GNN + target encoding | `0.9017` | `0.3675` | `0.3443` | `0.3940` |

This improved AUC and slightly improved default-class F1, but it still did not
reach the paper's reported F1.

## Important Warning

Target encoding must be fit only on training data. If validation or test labels
are used to create target-encoding features, the result is contaminated. The
completed target-encoding experiments used train-only encodings.
