"""Small date and parsing helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def month_add(yyyymm: int, months: int) -> int:
    year = yyyymm // 100
    month = yyyymm % 100
    month_index = year * 12 + (month - 1) + months
    new_year = month_index // 12
    new_month = month_index % 12 + 1
    return new_year * 100 + new_month


def month_range(start_yyyymm: int, months: int) -> list[int]:
    return [month_add(start_yyyymm, i) for i in range(months)]


def ensure_dirs(root: Path) -> None:
    for rel in ["data/processed", "results", "results/figures", "logs"]:
        (root / rel).mkdir(parents=True, exist_ok=True)


def delinquency_to_number(value: object) -> float:
    if pd.isna(value):
        return 0.0
    text = str(value).strip()
    if text == "":
        return 0.0
    if text.upper() in {"R", "RA"}:
        return 99.0
    try:
        return float(int(text))
    except ValueError:
        return 0.0


def safe_to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"": pd.NA}), errors="coerce")
