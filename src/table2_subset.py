"""Build a Table-2-sized processed panel for paper-faithful GNN runs.

The public repository does not expose the original ``df_train`` / ``df_test``
split objects.  This module therefore keeps the inference explicit: it selects
loan sets whose node counts match Table 2 and writes a separate processed folder
without changing the source data.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_COUNTS = {
    "train": 148_520,
    "validation": 82_180,
    "test": 96_490,
}


def build_table2_subset(
    root: Path,
    source_subdir: str,
    output_subdir: str,
    random_state: int = 7,
    train_count: int = TARGET_COUNTS["train"],
    validation_count: int = TARGET_COUNTS["validation"],
    test_count: int = TARGET_COUNTS["test"],
    train_validation_disjoint: bool = True,
) -> Path:
    source = root / "data" / source_subdir
    output = root / "data" / output_subdir
    panel_path = source / "window_panel.csv"
    snapshots_path = source / "snapshot_panel.csv"
    orig_path = source / "originations_clean.csv"
    if not panel_path.exists() or not snapshots_path.exists() or not orig_path.exists():
        raise FileNotFoundError(f"Missing processed inputs under {source}")

    panel = pd.read_csv(panel_path)
    snapshots = pd.read_csv(snapshots_path)
    originations = pd.read_csv(orig_path)

    train_windows = sorted(
        [window for window in panel["window_id"].dropna().unique() if str(window).startswith("train_")]
    )
    if len(train_windows) != 13:
        raise ValueError(f"Expected 13 train windows, found {len(train_windows)}")
    required_windows = [*train_windows, "test_01"]
    for window_id in required_windows:
        if window_id not in set(panel["window_id"]):
            raise ValueError(f"Missing window {window_id} in {panel_path}")

    ids_by_window = {
        window_id: set(panel.loc[panel["window_id"].eq(window_id), "id_loan"].astype(str))
        for window_id in required_windows
    }
    train_pool = set.intersection(*(ids_by_window[window] for window in train_windows))
    validation_pool = ids_by_window["train_13"].copy()
    test_pool = ids_by_window["test_01"].copy()

    labels = {
        window_id: (
            panel.loc[panel["window_id"].eq(window_id), ["id_loan", "default"]]
            .drop_duplicates("id_loan")
            .assign(id_loan=lambda frame: frame["id_loan"].astype(str))
            .set_index("id_loan")["default"]
            .astype(int)
        )
        for window_id in ["train_01", "train_13", "test_01"]
    }

    train_ids = stratified_sample(
        sorted(train_pool),
        labels["train_01"],
        train_count,
        random_state=random_state,
        salt="train",
    )
    if train_validation_disjoint:
        validation_pool = validation_pool - set(train_ids)
    validation_ids = stratified_sample(
        sorted(validation_pool),
        labels["train_13"],
        validation_count,
        random_state=random_state,
        salt="validation",
    )
    test_ids = stratified_sample(
        sorted(test_pool),
        labels["test_01"],
        test_count,
        random_state=random_state,
        salt="test",
    )

    selected_originations = originations[originations["id_loan"].astype(str).isin(set(train_ids) | set(validation_ids) | set(test_ids))].copy()

    panel_parts: list[pd.DataFrame] = []
    snapshot_parts: list[pd.DataFrame] = []
    train_id_set = set(train_ids)
    for window_id in train_windows:
        part = panel[panel["window_id"].eq(window_id) & panel["id_loan"].astype(str).isin(train_id_set)].copy()
        part["split"] = "train"
        panel_parts.append(part)
        snap = snapshots[snapshots["window_id"].eq(window_id) & snapshots["id_loan"].astype(str).isin(train_id_set)].copy()
        snap["split"] = "train"
        snapshot_parts.append(snap)

    validation_id_set = set(validation_ids)
    val_panel = panel[panel["window_id"].eq("train_13") & panel["id_loan"].astype(str).isin(validation_id_set)].copy()
    val_panel["window_id"] = "validation_01"
    val_panel["split"] = "validation"
    panel_parts.append(val_panel)
    val_snap = snapshots[snapshots["window_id"].eq("train_13") & snapshots["id_loan"].astype(str).isin(validation_id_set)].copy()
    val_snap["window_id"] = "validation_01"
    val_snap["split"] = "validation"
    snapshot_parts.append(val_snap)

    test_id_set = set(test_ids)
    test_panel = panel[panel["window_id"].eq("test_01") & panel["id_loan"].astype(str).isin(test_id_set)].copy()
    test_panel["split"] = "test"
    panel_parts.append(test_panel)
    test_snap = snapshots[snapshots["window_id"].eq("test_01") & snapshots["id_loan"].astype(str).isin(test_id_set)].copy()
    test_snap["split"] = "test"
    snapshot_parts.append(test_snap)

    out_panel = pd.concat(panel_parts, ignore_index=True)
    out_snapshots = pd.concat(snapshot_parts, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    selected_originations.to_csv(output / "originations_clean.csv", index=False)
    out_panel.to_csv(output / "window_panel.csv", index=False)
    out_snapshots.to_csv(output / "snapshot_panel.csv", index=False)

    graph_summary_path = source / "graph_summary.csv"
    if graph_summary_path.exists():
        pd.read_csv(graph_summary_path).to_csv(output / "graph_summary_source.csv", index=False)

    report = {
        "source_subdir": source_subdir,
        "output_subdir": output_subdir,
        "split_inference": (
            "The public repo does not expose df_train/df_test/validation. "
            "This folder deterministically samples Table-2-sized loan sets from the source processed panel."
        ),
        "random_state": random_state,
        "train_validation_disjoint": bool(train_validation_disjoint),
        "target_counts": {
            "train_01": train_count,
            "validation_01": validation_count,
            "test_01": test_count,
        },
        "actual_counts": {
            "train_01": int(out_panel.loc[out_panel["window_id"].eq("train_01"), "id_loan"].nunique()),
            "validation_01": int(out_panel.loc[out_panel["window_id"].eq("validation_01"), "id_loan"].nunique()),
            "test_01": int(out_panel.loc[out_panel["window_id"].eq("test_01"), "id_loan"].nunique()),
        },
        "default_rates": (
            out_panel[out_panel["window_id"].isin(["train_01", "validation_01", "test_01"])]
            .groupby("window_id")["default"]
            .agg(["sum", "mean"])
            .reset_index()
            .to_dict("records")
        ),
        "loan_pool_sizes": {
            "train_intersection": len(train_pool),
            "validation_window": len(ids_by_window["train_13"]),
            "test_window": len(test_pool),
        },
    }
    (output / "table2_subset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "results" / f"table2_subset_report_{output_subdir}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output


def stratified_sample(
    ids: list[str],
    labels: pd.Series,
    n: int,
    random_state: int,
    salt: str,
) -> list[str]:
    if len(ids) < n:
        raise ValueError(f"Cannot sample {n:,} ids from {len(ids):,} candidates for {salt}.")
    frame = pd.DataFrame({"id_loan": ids})
    frame["default"] = frame["id_loan"].map(labels).fillna(0).astype(int)
    rng = np.random.default_rng(_salted_seed(random_state, salt))
    parts = []
    for cls, group in frame.groupby("default", sort=True):
        target = int(round(n * len(group) / len(frame)))
        if cls == frame["default"].max():
            target = n - sum(len(part) for part in parts)
        target = min(target, len(group))
        chosen = rng.choice(group["id_loan"].to_numpy(), size=target, replace=False)
        parts.append(pd.Series(chosen))
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) < n:
        remaining = frame[~frame["id_loan"].isin(set(sampled))]["id_loan"].to_numpy()
        extra = rng.choice(remaining, size=n - len(sampled), replace=False)
        sampled = pd.concat([sampled, pd.Series(extra)], ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=_salted_seed(random_state, salt + "_shuffle"))
    return sampled.astype(str).tolist()


def _salted_seed(random_state: int, salt: str) -> int:
    digest = hashlib.blake2b(f"{int(random_state)}:{salt}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32)
