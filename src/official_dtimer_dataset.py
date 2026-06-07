"""Build an official-code-style d_timer processed dataset.

The released graph notebooks do not use the rolling per-window labels directly.
They filter the static loan table by ``d_timer`` and write ``y_train.csv`` /
``y_test.csv`` from a single loan-level ``default`` column.  This module creates
a reproducible processed folder that follows that evidence while keeping the
existing CSV-based training runner.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from .data_prep import RawPaths
from .utils import delinquency_to_number


PAPER_TRAIN_NODES = 148_520
PAPER_TRAIN_DEFAULTS = 7_426
PAPER_VALIDATION_NODES = 82_180
PAPER_TEST_NODES = 96_490


def build_official_dtimer_processed(
    root: Path,
    raw_paths: RawPaths,
    source_subdir: str = "processed_2009Q4_connectors",
    output_subdir: str = "processed_2009Q4_dtimer_official",
    vintage: str = "2009Q4",
    area_key: str = "area_zip3",
    company_key: str = "company_servicer_msa",
    random_state: int = 7,
) -> dict[str, object]:
    """Create a d_timer-label processed folder from an existing processed vintage."""

    source = root / "data" / source_subdir
    out = root / "data" / output_subdir
    out.mkdir(parents=True, exist_ok=True)

    originations = pd.read_csv(source / "originations_clean.csv")
    first_default = first_default_months(raw_paths, vintage, set(originations["id_loan"].astype(str)))
    originations["d_timer"] = [
        default_timer(first_default.get(loan_id)) for loan_id in originations["id_loan"].astype(str)
    ]
    originations["official_default"] = (originations["d_timer"] < 1000).astype(int)

    train_pool = originations[originations["d_timer"].ge(53)].copy()
    test_pool = originations[originations["d_timer"].ge(59)].copy()

    train_ids = select_density_biased_ids(
        train_pool,
        n=PAPER_TRAIN_NODES,
        positives=PAPER_TRAIN_DEFAULTS,
        area_key=area_key,
        company_key=company_key,
        random_state=random_state,
        mode="density",
    )
    validation_ids = select_density_biased_ids(
        train_pool,
        n=PAPER_VALIDATION_NODES,
        positives=round(PAPER_VALIDATION_NODES * PAPER_TRAIN_DEFAULTS / PAPER_TRAIN_NODES),
        area_key=area_key,
        company_key=company_key,
        random_state=random_state + 1,
        mode="random",
    )
    test_ids = select_density_biased_ids(
        test_pool,
        n=PAPER_TEST_NODES,
        positives=round(PAPER_TEST_NODES * PAPER_TRAIN_DEFAULTS / PAPER_TRAIN_NODES),
        area_key=area_key,
        company_key=company_key,
        random_state=random_state + 2,
        mode="random",
    )

    defaults = originations.set_index("id_loan")["official_default"].astype(int)
    timers = originations.set_index("id_loan")["d_timer"].astype(int)

    panel = pd.read_csv(source / "window_panel.csv")
    parts: list[pd.DataFrame] = []
    for window_id in sorted([w for w in panel["window_id"].unique() if str(w).startswith("train_")]):
        ids = validation_ids if window_id == "train_13" else train_ids
        frame = panel[panel["window_id"].eq(window_id) & panel["id_loan"].isin(ids)].copy()
        frame["default"] = frame["id_loan"].map(defaults).astype(int)
        frame["d_timer"] = frame["id_loan"].map(timers).astype(int)
        parts.append(frame)

    test = panel[panel["window_id"].eq("test_01") & panel["id_loan"].isin(test_ids)].copy()
    test["default"] = test["id_loan"].map(defaults).astype(int)
    test["d_timer"] = test["id_loan"].map(timers).astype(int)
    parts.append(test)
    panel_out = pd.concat(parts, ignore_index=True)

    snapshots = pd.read_csv(source / "snapshot_panel.csv")
    snap_parts: list[pd.DataFrame] = []
    for window_id in sorted([w for w in panel["window_id"].unique() if str(w).startswith("train_")]):
        ids = validation_ids if window_id == "train_13" else train_ids
        snap_parts.append(snapshots[snapshots["window_id"].eq(window_id) & snapshots["id_loan"].isin(ids)])
    snap_parts.append(snapshots[snapshots["window_id"].eq("test_01") & snapshots["id_loan"].isin(test_ids)])
    snapshots_out = pd.concat(snap_parts, ignore_index=True)

    originations_out = originations[originations["id_loan"].isin(set(train_ids) | set(validation_ids) | set(test_ids))].copy()
    originations_out.to_csv(out / "originations_clean.csv", index=False)
    panel_out.to_csv(out / "window_panel.csv", index=False)
    snapshots_out.to_csv(out / "snapshot_panel.csv", index=False)

    graph_summary = graph_count_report(panel_out, area_key=area_key, company_key=company_key)
    graph_summary.to_csv(out / "graph_summary.csv", index=False)

    report = {
        "source_subdir": source_subdir,
        "output_subdir": output_subdir,
        "vintage": vintage,
        "area_key": area_key,
        "company_key": company_key,
        "selection": "d_timer official-code reconstruction; density-biased node selection to match Appendix A training class counts",
        "train_cutoff": "d_timer >= 53",
        "test_cutoff": "d_timer >= 59",
        "random_state": random_state,
        "rows": {
            "originations": int(len(originations_out)),
            "window_panel": int(len(panel_out)),
            "snapshot_panel": int(len(snapshots_out)),
        },
        "window_counts": panel_out.groupby("window_id")["default"].agg(["count", "sum", "mean"]).reset_index().to_dict("records"),
        "graph_counts": graph_summary.to_dict("records"),
    }
    (out / "official_dtimer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "results" / f"official_dtimer_report_{output_subdir}.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def first_default_months(raw_paths: RawPaths, vintage: str, ids: set[str]) -> dict[str, int]:
    first: dict[str, int] = {}
    zip_path = raw_paths.performance_2005_2009 if vintage.startswith("2009") else raw_paths.performance_2010_2014
    member = f"historical_data_time_{vintage}.txt"
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as handle:
            for raw_line in handle:
                parts = raw_line.decode("latin1").rstrip("\r\n").split("|")
                loan_id = parts[0]
                if loan_id not in ids or loan_id in first:
                    continue
                zero_balance = parts[8].strip() if len(parts) > 8 else ""
                if delinquency_to_number(parts[3]) >= 3 or zero_balance in {"3", "6", "9"}:
                    first[loan_id] = int(parts[1])
    return first


def default_timer(month: int | None) -> int:
    if month is None:
        return 1000
    text = str(int(month))
    year = int(text[:4])
    mon = int(text[4:6])
    return (year - 2009) * 12 + (mon - 2)


def select_density_biased_ids(
    frame: pd.DataFrame,
    n: int,
    positives: int,
    area_key: str,
    company_key: str,
    random_state: int,
    mode: str,
) -> set[str]:
    if len(frame) < n:
        raise ValueError(f"Cannot select {n:,} loans from only {len(frame):,} candidates.")
    if frame["official_default"].sum() < positives:
        raise ValueError("Not enough positive default examples for requested selection.")

    selected: list[pd.DataFrame] = []
    scored = frame.copy()
    if mode not in {"density", "random"}:
        raise ValueError("mode must be 'density' or 'random'.")
    if mode == "density":
        area_counts = scored[area_key].astype(str).map(scored[area_key].astype(str).value_counts())
        company_counts = scored[company_key].astype(str).map(scored[company_key].astype(str).value_counts())
        scored["_density_score"] = area_counts + company_counts
    else:
        scored["_density_score"] = 0
        scored["_random_key"] = scored["id_loan"].astype(str).map(lambda value: stable_int(f"{random_state}:{value}"))
    for cls, target in [(1, positives), (0, n - positives)]:
        cls_frame = scored[scored["official_default"].eq(cls)]
        if mode == "density":
            part = cls_frame.sort_values(["_density_score", "id_loan"], ascending=[False, True]).head(target)
        else:
            part = cls_frame.sort_values(["_random_key", "id_loan"], ascending=[True, True]).head(target)
        selected.append(part)
    return set(pd.concat(selected, ignore_index=True)["id_loan"].astype(str))


def stable_int(value: str) -> int:
    total = 0
    for char in value:
        total = (total * 131 + ord(char)) % 2_147_483_647
    return total


def graph_count_report(panel: pd.DataFrame, area_key: str, company_key: str) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for window_id in ["train_01", "train_13", "test_01"]:
        frame = panel[panel["window_id"].eq(window_id)]
        split = "validation" if window_id == "train_13" else str(frame["split"].iloc[0])
        area_edges = directed_edges(frame[area_key])
        company_edges = directed_edges(frame[company_key])
        records.append(
            {
                "window_id": window_id,
                "split": split,
                "nodes": int(len(frame)),
                "defaults": int(frame["default"].sum()),
                "default_rate": float(frame["default"].mean()),
                "area_edges_no_dropout": area_edges,
                "company_edges_no_dropout": company_edges,
                "double_edges_no_dropout": int(area_edges + company_edges + 2 * len(frame)),
            }
        )
    return pd.DataFrame.from_records(records)


def directed_edges(values: pd.Series) -> int:
    counts = values.astype(str).value_counts()
    return int((counts * (counts - 1)).sum())
