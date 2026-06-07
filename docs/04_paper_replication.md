# Paper Replication Attempt

This document separates the exact paper method from our local reconstruction.

## Paper Model

The paper's main model is an attention-based dynamic multilayer graph neural
network for loan default prediction.

The key method is:

```text
monthly loan graph snapshots
    -> graph attention layer
    -> recurrent layer across time
    -> temporal attention
    -> default probability
```

The model uses:

- six monthly snapshots per input window,
- one-year-ahead default label,
- area graph,
- company graph,
- double-layer area-company graph,
- graph dropout where only 50% of nodes have graph connections,
- Adam optimizer,
- learning rate `0.001`,
- 200 epochs,
- early stopping after 50 epochs,
- A100 40 GB GPU in the paper.

## Paper Train/Test Setup

The paper states:

| Element | Paper setup |
| --- | --- |
| Loan origination years | 2009 and 2010 |
| Training behavior | January 2012 to June 2013 |
| Testing behavior | July 2013 to December 2013 |
| Rolling window length | Six months |
| Training windows | 13 |
| Test windows | 1 |
| Prediction horizon | 12 months after the last snapshot |

## Paper Graph Sizes

Paper Table 2 reports:

| Set | Area nodes | Area edges | Company nodes | Company edges | Double nodes | Double edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 148,520 | 16,368,244 | 148,520 | 91,486,176 | 297,040 | 108,151,460 |
| Validation | 82,180 | 4,725,842 | 82,180 | 27,735,664 | 164,360 | 32,625,866 |
| Test | 96,490 | 6,761,051 | 96,490 | 38,404,277 | 192,980 | 45,358,308 |

These graph sizes are much larger than a typical laptop/desktop experiment.

## What We Recovered From The Official Repo

The current official repo could not be run directly. However, historical commits
showed important missing details:

- The double-layer graph duplicates each loan.
- One copy belongs to the area layer.
- One copy belongs to the company layer.
- Twin edges connect the two copies of the same loan.
- Labels are loan-level labels from the original first-layer loans.
- The model uses six-period temporal attention.

## What Was Still Missing

The public paper/code did not fully expose:

- exact GAT head count,
- exact hidden channel size,
- exact dense decoder size,
- exact validation split logic,
- exact F1 thresholding/averaging convention,
- exact final alignment between duplicated double-layer nodes and single
  loan-level labels,
- fully scripted generation of all PyTorch Geometric snapshots.

Because of this, our code is a careful reconstruction, not a perfect clone.

## Most Faithful Completed GNN Run

The closest completed run used:

- Table2-sized node counts,
- double-layer area-company graph,
- six monthly snapshots,
- 50% graph dropout,
- GAT-LSTM-ATT official-style recurrent cell,
- validation-selected threshold for default F1,
- edge cap of `100k` edges per snapshot due to hardware limits.

Result:

| Metric | Value |
| --- | ---: |
| AUC | `0.8777` |
| Average precision | `0.2069` |
| Default-class F1 | `0.3457` |
| Weighted F1 | `0.9730` |

The AUC is strong. The strict default-class F1 is still far below the paper's
reported F1.
