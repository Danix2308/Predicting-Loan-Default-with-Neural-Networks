"""Streaming Freddie Mac preprocessing for the DYMGNN paper replication."""

from __future__ import annotations

import json
import gc
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    BEHAVIOR_FEATURES,
    ORIGINATION_COLUMNS,
    ORIGINATION_USECOLS,
    PERFORMANCE_COLUMNS,
    PERFORMANCE_USECOLS,
    STATIC_FEATURES,
    VINTAGES,
    WINDOW_START_TEST,
    WINDOW_STARTS_TRAIN,
)
from .utils import delinquency_to_number, month_add, month_range, safe_to_numeric


@dataclass(frozen=True)
class RawPaths:
    originations: Path
    performance_2005_2009: Path
    performance_2010_2014: Path


def default_raw_paths(root: Path) -> RawPaths:
    raw = root / "data" / "raw"
    return RawPaths(
        originations=raw / "originations_data.zip",
        performance_2005_2009=raw / "performance_2005_2009.zip",
        performance_2010_2014=raw / "performance_2010_2014.zip",
    )


def verify_raw_files(raw_paths: RawPaths) -> pd.DataFrame:
    expected = {
        raw_paths.originations.name: 928058962,
        raw_paths.performance_2005_2009.name: 6072616417,
        raw_paths.performance_2010_2014.name: 7951051304,
    }
    records = []
    for path in [raw_paths.originations, raw_paths.performance_2005_2009, raw_paths.performance_2010_2014]:
        size = path.stat().st_size if path.exists() else 0
        records.append(
            {
                "file": path.name,
                "path": str(path),
                "exists": path.exists(),
                "bytes": size,
                "expected_bytes": expected[path.name],
                "size_matches": size == expected[path.name],
            }
        )
    return pd.DataFrame.from_records(records)


def _origination_member(vintage: str) -> str:
    return f"originations data/historical_data_{vintage}.txt"


def _performance_member(vintage: str) -> str:
    return f"historical_data_time_{vintage}.txt"


def _performance_zip_for_vintage(raw_paths: RawPaths, vintage: str) -> Path:
    year = int(vintage[:4])
    if year <= 2009:
        return raw_paths.performance_2005_2009
    return raw_paths.performance_2010_2014


def load_originations(
    raw_paths: RawPaths,
    sample_loans: int = 20_000,
    random_state: int = 7,
    vintages: list[str] | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    selected_vintages = vintages or VINTAGES
    with zipfile.ZipFile(raw_paths.originations) as zf:
        for vintage in selected_vintages:
            with zf.open(_origination_member(vintage)) as handle:
                frame = pd.read_csv(
                    handle,
                    sep="|",
                    header=None,
                    names=ORIGINATION_COLUMNS,
                    usecols=ORIGINATION_USECOLS,
                    dtype=str,
                )
                frame["vintage"] = vintage
                frames.append(_clean_originations(frame))

    orig = pd.concat(frames, ignore_index=True)
    orig.drop_duplicates("id_loan", inplace=True)

    if sample_loans and sample_loans > 0 and len(orig) > sample_loans:
        rng = np.random.default_rng(random_state)
        keep = rng.choice(orig["id_loan"].to_numpy(), size=sample_loans, replace=False)
        orig = orig[orig["id_loan"].isin(set(keep))].copy()
        orig.reset_index(drop=True, inplace=True)

    orig.insert(0, "node_id", np.arange(1, len(orig) + 1))
    return orig


def _clean_originations(orig: pd.DataFrame) -> pd.DataFrame:
    data = orig.copy()
    for col in ["fico", "mi_pct", "cnt_units", "dti", "orig_upb", "ltv", "orig_loan_term", "cnt_borr"]:
        data[col] = safe_to_numeric(data[col])

    data.loc[data["fico"] == 9999, "fico"] = np.nan
    data.loc[data["mi_pct"] == 999, "mi_pct"] = np.nan
    data.loc[data["cnt_units"] == 99, "cnt_units"] = np.nan
    data.loc[data["dti"] == 999, "dti"] = np.nan
    data.loc[data["ltv"] == 999, "ltv"] = np.nan
    data.loc[data["cnt_borr"] == 99, "cnt_borr"] = np.nan

    data["if_fthb"] = data["flag_fthb"].map({"Y": 1, "N": 0})
    data = data[data["if_fthb"].notna()].copy()

    data["if_prim_res"] = (data["occpy_sts"] == "P").astype(int)
    data["if_corr"] = (data["channel"] == "C").astype(int)
    data["if_sf"] = (data["prop_type"] == "SF").astype(int)
    data["if_purc"] = (data["loan_purpose"] == "P").astype(int)
    data["if_sc"] = (data["super_conforming_flag"].fillna("N") == "Y").astype(int)
    data["provider"] = data["seller_name"].fillna("UNKNOWN").replace("", "UNKNOWN")
    data["servicer_provider"] = data["servicer_name"].fillna("UNKNOWN").replace("", "UNKNOWN")
    data["cd_msa_key"] = data["cd_msa"].fillna("NA").replace("", "NA")
    data["state_key"] = data["st"].fillna("NA").replace("", "NA")
    zipcode = data["zipcode"].fillna("").astype(str).str.replace(".0", "", regex=False).str.zfill(5)
    data["area"] = zipcode.str[:2]
    data["area_zip2"] = zipcode.str[:2]
    data["area_zip3"] = zipcode.str[:3]
    data["area_zip5"] = zipcode
    for col in ["area", "area_zip2", "area_zip3", "area_zip5"]:
        data.loc[data[col].str.strip().eq(""), col] = "NA"
    data["company_seller_msa"] = data["provider"].astype(str) + "|" + data["cd_msa_key"].astype(str)
    data["company_servicer_msa"] = data["servicer_provider"].astype(str) + "|" + data["cd_msa_key"].astype(str)
    data["company_seller_zip2"] = data["provider"].astype(str) + "|" + data["area_zip2"].astype(str)
    data["company_servicer_zip2"] = data["servicer_provider"].astype(str) + "|" + data["area_zip2"].astype(str)

    numeric_cols = STATIC_FEATURES + ["orig_upb", "orig_loan_term"]
    for col in numeric_cols:
        data[col] = safe_to_numeric(data[col])
        data[col] = data[col].fillna(data[col].median())

    return data[
        [
            "id_loan",
            "vintage",
            "area",
            "area_zip2",
            "area_zip3",
            "area_zip5",
            "provider",
            "servicer_provider",
            "cd_msa_key",
            "state_key",
            "company_seller_msa",
            "company_servicer_msa",
            "company_seller_zip2",
            "company_servicer_zip2",
            *STATIC_FEATURES,
            "orig_upb",
            "orig_loan_term",
        ]
    ].drop_duplicates("id_loan")


def load_performance_for_loans(
    raw_paths: RawPaths,
    loan_ids: set[str],
    chunksize: int = 250_000,
    vintages: list[str] | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    selected_vintages = vintages or VINTAGES
    wanted_months = set(month_range(201201, 36))
    wanted_month_bytes = {str(month).encode("ascii") for month in wanted_months}
    loan_id_bytes = {loan_id.encode("ascii") for loan_id in loan_ids}

    for vintage in selected_vintages:
        zip_path = _performance_zip_for_vintage(raw_paths, vintage)
        records: list[list[str]] = []
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(_performance_member(vintage)) as handle:
                for raw_line in handle:
                    loan_id_raw = raw_line[:12]
                    if loan_id_raw not in loan_id_bytes:
                        continue
                    cycle_raw = raw_line[13:19]
                    if cycle_raw not in wanted_month_bytes:
                        continue
                    parts = raw_line.decode("latin1").rstrip("\r\n").split("|")
                    if len(parts) < 11:
                        continue
                    records.append([parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[8], parts[10]])
                    if len(records) >= chunksize:
                        chunk = pd.DataFrame(records, columns=PERFORMANCE_USECOLS)
                        frames.append(_clean_performance_chunk(chunk))
                        records = []
        if records:
            chunk = pd.DataFrame(records, columns=PERFORMANCE_USECOLS)
            frames.append(_clean_performance_chunk(chunk))

    if not frames:
        return pd.DataFrame(columns=["id_loan", "svcg_cycle", *BEHAVIOR_FEATURES, "default_90p"])

    perf = pd.concat(frames, ignore_index=True)
    perf.sort_values(["id_loan", "svcg_cycle"], inplace=True)
    perf.drop_duplicates(["id_loan", "svcg_cycle"], keep="first", inplace=True)
    return perf


def load_performance_for_window_eligible_loans(
    raw_paths: RawPaths,
    loan_ids: set[str],
    chunksize: int = 250_000,
    vintages: list[str] | None = None,
) -> tuple[pd.DataFrame, set[str]]:
    """Two-pass full-data performance load.

    The full 2009/2010 vintages contain millions of originations. Keeping every
    2012-2014 performance row in memory is unnecessary because the paper only
    models loans present in at least one six-month window. The first pass builds
    compact month/default bitmasks, then the second pass keeps detailed rows only
    for loans that can enter a model window.
    """

    loan_id_list = list(loan_ids)
    selected_vintages = vintages or VINTAGES
    loan_index = {loan_id.encode("ascii"): idx for idx, loan_id in enumerate(loan_id_list)}
    wanted_months = month_range(201201, 36)
    month_to_bit = {month: np.uint64(1 << idx) for idx, month in enumerate(wanted_months)}
    wanted_month_bytes = {str(month).encode("ascii") for month in wanted_months}

    month_bits = np.zeros(len(loan_id_list), dtype=np.uint64)
    age_bits = np.zeros(len(loan_id_list), dtype=np.uint8)
    for vintage in selected_vintages:
        zip_path = _performance_zip_for_vintage(raw_paths, vintage)
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(_performance_member(vintage)) as handle:
                for raw_line in handle:
                    loan_id_raw = raw_line[:12]
                    loan_idx = loan_index.get(loan_id_raw)
                    if loan_idx is None:
                        continue
                    parts: list[str] | None = None
                    if age_bits[loan_idx] != 3:
                        parts = raw_line.decode("latin1").rstrip("\r\n").split("|")
                        if len(parts) > 4:
                            try:
                                loan_age = int(float(parts[4]))
                            except (TypeError, ValueError):
                                loan_age = None
                            if loan_age == 0:
                                age_bits[loan_idx] |= 1
                            elif loan_age == 60:
                                age_bits[loan_idx] |= 2
                    cycle_raw = raw_line[13:19]
                    if cycle_raw not in wanted_month_bytes:
                        continue
                    month = int(cycle_raw)
                    bit = month_to_bit[month]
                    month_bits[loan_idx] |= bit

    window_masks = []
    for start in [*WINDOW_STARTS_TRAIN, WINDOW_START_TEST]:
        mask = np.uint64(0)
        for month in month_range(start, 6):
            mask |= month_to_bit[month]
        window_masks.append(mask)

    eligible_mask = np.zeros(len(loan_id_list), dtype=bool)
    for mask in window_masks:
        eligible_mask |= (month_bits & mask) == mask
    eligible_mask &= age_bits == 3
    eligible_indices = np.flatnonzero(eligible_mask)
    eligible_bytes = {loan_id_list[idx].encode("ascii") for idx in eligible_indices}
    if not eligible_bytes:
        return pd.DataFrame(columns=["id_loan", "svcg_cycle", *BEHAVIOR_FEATURES, "default_90p"]), set()
    eligible_ids = {loan_id.decode("ascii") for loan_id in eligible_bytes}
    print(f"Loans eligible for at least one six-month window: {len(eligible_ids):,}", flush=True)

    del loan_index
    del loan_id_list
    del month_bits
    del age_bits
    del eligible_mask
    del eligible_indices
    gc.collect()

    frames: list[pd.DataFrame] = []
    for vintage in selected_vintages:
        zip_path = _performance_zip_for_vintage(raw_paths, vintage)
        records: list[list[str]] = []
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(_performance_member(vintage)) as handle:
                for raw_line in handle:
                    loan_id_raw = raw_line[:12]
                    if loan_id_raw not in eligible_bytes:
                        continue
                    cycle_raw = raw_line[13:19]
                    if cycle_raw not in wanted_month_bytes:
                        continue
                    parts = raw_line.decode("latin1").rstrip("\r\n").split("|")
                    if len(parts) < 11:
                        continue
                    records.append([parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[8], parts[10]])
                    if len(records) >= chunksize:
                        chunk = pd.DataFrame(records, columns=PERFORMANCE_USECOLS)
                        frames.append(_clean_performance_chunk(chunk))
                        records = []
        if records:
            chunk = pd.DataFrame(records, columns=PERFORMANCE_USECOLS)
            frames.append(_clean_performance_chunk(chunk))

    perf = pd.concat(frames, ignore_index=True)
    perf.sort_values(["id_loan", "svcg_cycle"], inplace=True)
    perf.drop_duplicates(["id_loan", "svcg_cycle"], keep="first", inplace=True)
    return perf, eligible_ids


def _clean_performance_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    data = chunk.copy()
    data["svcg_cycle"] = safe_to_numeric(data["svcg_cycle"]).astype("Int64")
    for col in ["current_upb", "loan_age", "mths_remng", "current_int_rt"]:
        data[col] = safe_to_numeric(data[col])
    zero_balance = safe_to_numeric(data["zero_balance_code"]).fillna(0)

    delq_num = data["delq_sts"].map(delinquency_to_number)
    data["if_delq_sts"] = ((delq_num >= 1) & (delq_num <= 2)).astype(int)
    data["default_90p"] = ((delq_num >= 3) | (zero_balance.isin([3, 6, 9]))).astype(int)
    return data[["id_loan", "svcg_cycle", "current_upb", "if_delq_sts", "mths_remng", "current_int_rt", "default_90p"]]


def build_window_panel(orig: pd.DataFrame, perf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    windows = [(f"train_{i + 1:02d}", start, "train") for i, start in enumerate(WINDOW_STARTS_TRAIN)]
    windows.append(("test_01", WINDOW_START_TEST, "test"))

    rows: list[dict[str, object]] = []
    snapshots: list[pd.DataFrame] = []
    graph_records: list[dict[str, object]] = []

    orig_index = orig.set_index("id_loan")
    perf_indexed = perf.set_index(["id_loan", "svcg_cycle"]).sort_index()
    loan_months = perf.groupby("id_loan")["svcg_cycle"].apply(set).to_dict()
    default_months = perf[perf["default_90p"] == 1].groupby("id_loan")["svcg_cycle"].apply(set).to_dict()

    for window_id, start, split in windows:
        snapshot_months = month_range(start, 6)
        future_months = month_range(month_add(start, 6), 12)
        eligible_ids = [
            loan_id
            for loan_id, months in loan_months.items()
            if all(month in months for month in snapshot_months)
        ]
        if not eligible_ids:
            continue

        for month in snapshot_months:
            snap = perf[
                perf["id_loan"].isin(eligible_ids)
                & perf["svcg_cycle"].eq(month)
            ][["id_loan", "svcg_cycle", *BEHAVIOR_FEATURES]].copy()
            snap.insert(1, "window_id", window_id)
            snap.insert(2, "split", split)
            snapshots.append(snap)
            graph_records.extend(_graph_summary_for_snapshot(orig_index.loc[eligible_ids], window_id, split, month))

        window_perf = perf[perf["id_loan"].isin(eligible_ids) & perf["svcg_cycle"].isin(snapshot_months)]
        agg = window_perf.groupby("id_loan").agg(
            current_upb_mean=("current_upb", "mean"),
            current_upb_last=("current_upb", "last"),
            if_delq_sts_max=("if_delq_sts", "max"),
            mths_remng_mean=("mths_remng", "mean"),
            mths_remng_last=("mths_remng", "last"),
            current_int_rt_mean=("current_int_rt", "mean"),
            current_int_rt_last=("current_int_rt", "last"),
        )
        static = orig_index.loc[eligible_ids]
        frame = static.join(agg, how="inner").reset_index()
        frame["window_id"] = window_id
        frame["split"] = split
        frame["window_start"] = start
        frame["window_end"] = snapshot_months[-1]
        frame["default"] = [
            int(any(month in default_months.get(loan_id, set()) for month in future_months))
            for loan_id in frame["id_loan"]
        ]
        rows.extend(frame.to_dict("records"))

    panel = pd.DataFrame.from_records(rows)
    snapshot_panel = pd.concat(snapshots, ignore_index=True) if snapshots else pd.DataFrame()
    graph_summary = pd.DataFrame.from_records(graph_records)
    return panel, snapshot_panel, graph_summary


def _graph_summary_for_snapshot(static: pd.DataFrame, window_id: str, split: str, month: int) -> list[dict[str, object]]:
    records = []
    for layer, column in [("area", "area"), ("company", "provider")]:
        counts = static.groupby(column).size()
        directed_edges = int((counts * (counts - 1)).sum())
        undirected_edges = int((counts * (counts - 1) // 2).sum())
        records.append(
            {
                "window_id": window_id,
                "split": split,
                "svcg_cycle": month,
                "layer": layer,
                "nodes": int(len(static)),
                "groups": int(len(counts)),
                "directed_edges_no_self": directed_edges,
                "undirected_edges_no_self": undirected_edges,
                "largest_group": int(counts.max()) if len(counts) else 0,
            }
        )
    return records


def write_processing_report(
    root: Path,
    raw_manifest: pd.DataFrame,
    orig: pd.DataFrame,
    perf: pd.DataFrame | int,
    panel: pd.DataFrame,
    sample_loans: int,
) -> None:
    performance_rows = perf if isinstance(perf, int) else len(perf)
    report = {
        "sample_loans": sample_loans,
        "raw_files": raw_manifest.to_dict("records"),
        "originations_rows": int(len(orig)),
        "performance_rows_201201_201412": int(performance_rows),
        "window_panel_rows": int(len(panel)),
        "window_panel_rows_by_split": panel.groupby("split").size().to_dict() if not panel.empty else {},
        "default_rate_by_split": panel.groupby("split")["default"].mean().to_dict() if not panel.empty else {},
    }
    out = root / "results" / "processing_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
