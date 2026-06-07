# Models In Plain English

This project includes both simple models and graph neural network models.

## 1. Logistic Regression

This is the simplest baseline.

It learns a weighted formula:

```text
default risk = weight_1 * FICO + weight_2 * DTI + ...
```

It does not use graph connections.

## 2. Random Forest

This model builds many decision trees and averages them.

It can learn nonlinear rules like:

```text
If FICO is low and DTI is high and the loan is already delinquent,
then default risk is higher.
```

It does not use graph connections.

## 3. Histogram Gradient Boosting

This is a stronger tree model. It builds trees sequentially, where each new tree
tries to fix mistakes from the previous trees.

This became our strongest non-GNN baseline.

## 4. Target-Encoded Tree Model

This was one of our innovation attempts.

We added train-only smoothed risk averages for connector groups such as ZIP area
or company/provider. For example:

```text
What was the default rate among loans in this ZIP3 group in the training set?
```

This helped default-class F1 a lot, but it is not the paper's neural network.

## 5. GAT-LSTM-ATT

This is the paper-style model.

It has three main parts:

| Part | Meaning |
| --- | --- |
| GAT | Learns from connected loans in each monthly graph |
| LSTM | Learns how the loan's risk evolves over six months |
| ATT | Learns which month matters most |

The model workflow is:

```text
Six monthly graph snapshots
        |
        v
GAT learns neighbor information inside each month
        |
        v
LSTM learns how the monthly representations evolve
        |
        v
Temporal attention combines the six months
        |
        v
Decoder predicts default probability
```

## 6. Official-Style GAT-LSTM-ATT

After reading the official code, we built a closer reconstruction where the GAT
operation is inside the LSTM gates:

- input gate,
- forget gate,
- cell candidate,
- output gate.

This is closer to the paper/code than our earliest interpretation.

## Important Metric Distinction

There are different kinds of F1:

| Metric | Meaning |
| --- | --- |
| Default-class F1 | F1 only for defaulted loans. This is strict and hard. |
| Weighted F1 | Average across classes, weighted by class frequency. This can be high when most loans do not default. |
| Micro F1 | Overall classification accuracy-style F1. Also high in imbalanced data. |

The paper reports F1 around `0.8`, but the public code does not fully expose the
exact F1 convention. Our strict default-class F1 is much lower than our
weighted/micro F1.
