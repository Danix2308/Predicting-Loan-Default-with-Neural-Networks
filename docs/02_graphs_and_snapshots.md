# Graphs And Snapshots

The graph is the part that makes this project different from a normal loan
default model.

## Nodes

Each node represents one mortgage loan.

If there are 100,000 loans in a window, the single-layer graph has 100,000
nodes.

## Edges

Edges connect loans that share a connector.

The paper uses two main connector ideas:

| Layer | Connector idea |
| --- | --- |
| Area layer | Borrowers in the same geographical area |
| Company layer | Loans connected by lending company/provider |

So if Loan A and Loan B are in the same area, they are connected in the area
graph. If they share the same company/provider, they are connected in the
company graph.

## Snapshots

A snapshot is one graph for one month.

The model reads six snapshots at a time:

```text
Snapshot 1 -> Snapshot 2 -> Snapshot 3 -> Snapshot 4 -> Snapshot 5 -> Snapshot 6
```

Each snapshot has the same loans within a six-month window, but the monthly
behavior features can change.

## Double-Layer Graph

The historical official repository showed that the double-layer graph works by
duplicating every loan.

For each real loan:

```text
Loan i in area layer
Loan i in company layer
```

Then the two copies are connected by twin edges:

```text
area copy of Loan i <-> company copy of Loan i
```

This means the model can learn from both:

- geographical neighbors,
- company/provider neighbors,
- the relationship between the two versions of the same loan.

## Graph Dropout

The paper says it randomly selects only 50% of nodes in each snapshot to have
connections. That means at least half of the nodes are isolated from neighbors
in each snapshot.

We implemented this idea as graph dropout.

## Edge Caps

The paper-scale double-layer graph has tens of millions of edges. On the local
PC, building the full graph was too expensive, so many completed runs used an
edge cap such as `100k` edges per snapshot.

This is one of the biggest differences between our completed local runs and the
paper-scale experiment.
