# Data Pipeline

The paper uses Freddie Mac Single-Family Loan-Level data.

Each loan has two kinds of information:

| Data type | Examples |
| --- | --- |
| Application/origination data | FICO score, debt-to-income ratio, loan-to-value ratio, first-time homebuyer flag |
| Monthly performance data | current unpaid balance, delinquency status, remaining months, current interest rate |

## Paper Data Window

The paper states:

| Element | Paper setup |
| --- | --- |
| Loan origination years | 2009 and 2010 |
| Training behavior period | January 2012 to June 2013 |
| Testing behavior period | July 2013 to December 2013 |
| Input window | Six months of behavior |
| Label | Default within 12 months after the last snapshot |

The training period has 18 months. With six-month rolling windows, that gives
13 training windows. The test period gives one six-month test window.

## Label

The label is `default`.

In this project, `default = 1` means the loan becomes 90 days or more delinquent
within the next 12 months after the last month in the six-month input window.

Example:

```text
Input months: January 2012 through June 2012
Prediction horizon: July 2012 through June 2013
Label: 1 if the loan becomes 90+ days delinquent during that horizon
```

## Features Used

The paper feature list includes:

- `fico`
- `if_fthb`
- `mi_pct`
- `cnt_units`
- `if_prim_res`
- `dti`
- `ltv`
- `if_corr`
- `if_sf`
- `if_purc`
- `cnt_borr`
- `if_sc`
- `current_upb`
- `if_delq_sts`
- `mths_remng`
- `current_int_rt`
- `default`

Some features are fixed at origination. Some change month to month.

## Local Data Choices

We downloaded open Freddie Mac ZIP mirrors and verified the files locally. The
raw files are not meant to be committed to Git.

The project has several processed folders because we tried different levels of
scale:

| Processed folder | Meaning |
| --- | --- |
| `data/processed` | Early sample pipeline |
| `data/processed_2009Q1_*` | Smaller 2009Q1-focused experiments |
| `data/processed_table2_*` | Table2-sized subsets built to match paper node counts |
| `data/processed_500k_2009_2010` | Larger sample attempt across 2009-2010 vintages |

The full 2009-2010 pipeline was too heavy for the local PC during panel
construction, so the completed GNN runs use samples and Table2-sized subsets.
