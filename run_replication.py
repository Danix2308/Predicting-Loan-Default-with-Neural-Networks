"""Command-line runner for the Freddie Mac DYMGNN paper replication."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from src.baselines import run_baselines
from src.data_prep import (
    build_window_panel,
    default_raw_paths,
    load_originations,
    load_performance_for_window_eligible_loans,
    load_performance_for_loans,
    verify_raw_files,
    write_processing_report,
)
from src.dymgnn_experiment import run_gat_lstm_att_experiment, resolve_validation_window
from src.official_dtimer_dataset import build_official_dtimer_processed
from src.official_style_experiment import run_official_style_gat_lstm_att_experiment
from src.schema import VINTAGES
from src.table2_subset import build_table2_subset
from src.utils import ensure_dirs


ROOT = Path(__file__).resolve().parent
PAPER_TABLE2 = {
    ("Training", "area_nodes"): 148_520,
    ("Training", "area_edges"): 16_368_244,
    ("Training", "company_nodes"): 148_520,
    ("Training", "company_edges"): 91_486_176,
    ("Training", "double_nodes"): 297_040,
    ("Training", "double_edges"): 108_151_460,
    ("Validation", "area_nodes"): 82_180,
    ("Validation", "area_edges"): 4_725_842,
    ("Validation", "company_nodes"): 82_180,
    ("Validation", "company_edges"): 27_735_664,
    ("Validation", "double_nodes"): 164_360,
    ("Validation", "double_edges"): 32_625_866,
    ("Test", "area_nodes"): 96_490,
    ("Test", "area_edges"): 6_761_051,
    ("Test", "company_nodes"): 96_490,
    ("Test", "company_edges"): 38_404_277,
    ("Test", "double_nodes"): 192_980,
    ("Test", "double_edges"): 45_358_308,
}


def cmd_verify(args: argparse.Namespace) -> None:
    ensure_dirs(ROOT)
    manifest = verify_raw_files(default_raw_paths(ROOT))
    manifest.to_csv(ROOT / "results" / "data_download_manifest.csv", index=False)
    print(manifest.to_string(index=False))
    if args.hash:
        for _, row in manifest.iterrows():
            path = Path(row["path"])
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            print(f"{path.name}: md5:{digest}")


def cmd_prepare(args: argparse.Namespace) -> None:
    ensure_dirs(ROOT)
    raw_paths = default_raw_paths(ROOT)
    manifest = verify_raw_files(raw_paths)
    if not bool(manifest["size_matches"].all()):
        raise SystemExit("Raw file verification failed. Download the required ZIPs before preprocessing.")

    vintages = getattr(args, "vintages", None) or VINTAGES
    print(f"Loading originations with sample_loans={args.sample_loans}, vintages={','.join(vintages)}...", flush=True)
    orig = load_originations(raw_paths, sample_loans=args.sample_loans, random_state=args.random_state, vintages=vintages)
    print(f"Originations retained: {len(orig):,}", flush=True)

    if args.sample_loans == 0:
        print("Two-pass streaming performance records for full paper-window eligibility...", flush=True)
        perf, eligible_ids = load_performance_for_window_eligible_loans(
            raw_paths,
            set(orig["id_loan"]),
            chunksize=args.chunksize,
            vintages=vintages,
        )
        orig = orig[orig["id_loan"].isin(eligible_ids)].copy()
        orig.reset_index(drop=True, inplace=True)
        print(f"Originations eligible for at least one paper window: {len(orig):,}", flush=True)
    else:
        print("Streaming performance records for retained loans...", flush=True)
        perf = load_performance_for_loans(raw_paths, set(orig["id_loan"]), chunksize=args.chunksize, vintages=vintages)
    print(f"Performance rows retained: {len(perf):,}", flush=True)

    print("Building six-month rolling windows and one-year-ahead labels...", flush=True)
    panel, snapshots, graph_summary = build_window_panel(orig, perf)
    performance_rows = len(perf)
    processed = ROOT / "data" / args.processed_subdir
    processed.mkdir(parents=True, exist_ok=True)
    orig.to_csv(processed / "originations_clean.csv", index=False)
    if getattr(args, "write_performance", False):
        perf.to_csv(processed / "performance_201201_201412.csv", index=False)
    else:
        del perf
        gc.collect()
    panel.to_csv(processed / "window_panel.csv", index=False)
    snapshots.to_csv(processed / "snapshot_panel.csv", index=False)
    graph_summary.to_csv(processed / "graph_summary.csv", index=False)
    manifest.to_csv(ROOT / "results" / "data_download_manifest.csv", index=False)
    write_processing_report(ROOT, manifest, orig, performance_rows, panel, args.sample_loans)
    if args.processed_subdir != "processed":
        report_path = ROOT / "results" / f"processing_report_{args.processed_subdir}.json"
        report = {
            "processed_subdir": args.processed_subdir,
            "vintages": vintages,
            "sample_loans": args.sample_loans,
            "originations_rows": int(len(orig)),
            "performance_rows_201201_201412": int(performance_rows),
            "window_panel_rows": int(len(panel)),
            "window_panel_rows_by_split": panel.groupby("split").size().to_dict() if not panel.empty else {},
            "default_rate_by_split": panel.groupby("split")["default"].mean().to_dict() if not panel.empty else {},
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Window panel rows: {len(panel):,}", flush=True)
    if not panel.empty:
        print(panel.groupby("split")["default"].agg(["count", "mean"]).to_string(), flush=True)


def cmd_baselines(args: argparse.Namespace) -> None:
    ensure_dirs(ROOT)
    panel_path = ROOT / "data" / "processed" / "window_panel.csv"
    if not panel_path.exists():
        raise SystemExit("Missing data/processed/window_panel.csv. Run prepare first.")
    panel = pd.read_csv(panel_path)
    metrics = run_baselines(panel, ROOT, random_state=args.random_state)
    print(metrics.to_string(index=False))


def cmd_dymgnn(args: argparse.Namespace) -> None:
    ensure_dirs(ROOT)
    max_edges = args.max_edges_per_snapshot if args.max_edges_per_snapshot > 0 else None
    metrics = run_gat_lstm_att_experiment(
        root=ROOT,
        layer_types=args.layers,
        epochs=args.epochs,
        early_stop=args.early_stop,
        random_state=args.random_state,
        dropout_ratio=args.graph_dropout,
        max_edges_per_snapshot=max_edges,
        validation_window=args.validation_window,
        bootstrap_samples=args.bootstrap_samples,
        use_pos_weight=args.use_pos_weight,
        heads=args.heads,
        hidden_channels=args.hidden_channels,
        decoder_hidden=args.decoder_hidden,
        model_dropout=args.model_dropout,
        double_handling=args.double_handling,
        processed_subdir=args.processed_subdir,
        run_tag=args.run_tag,
        area_key=args.area_key,
        company_key=args.company_key,
    )
    print(metrics.to_string(index=False))


def cmd_table2_check(args: argparse.Namespace) -> None:
    ensure_dirs(ROOT)
    processed = ROOT / "data" / args.processed_subdir
    panel_path = processed / "window_panel.csv"
    if not panel_path.exists():
        raise SystemExit(f"Missing {panel_path}. Run prepare first.")
    panel = pd.read_csv(panel_path)
    val_window = args.validation_window or resolve_validation_window(panel, None)
    windows = [
        ("Training", "train_01"),
        ("Validation", val_window),
        ("Test", "test_01"),
    ]

    records = []
    for set_name, window_id in windows:
        frame = panel[panel["window_id"].eq(window_id)].copy()
        if frame.empty:
            raise SystemExit(f"Window {window_id} not found in {panel_path}.")
        counts = graph_counts_for_window(
            frame,
            area_key=args.area_key,
            company_key=args.company_key,
            graph_dropout=args.graph_dropout,
            random_state=args.random_state,
            window_id=window_id,
        )
        for metric, local_value in counts.items():
            paper_value = PAPER_TABLE2.get((set_name, metric))
            records.append(
                {
                    "set": set_name,
                    "window_id": window_id,
                    "metric": metric,
                    "local": int(local_value),
                    "paper": int(paper_value) if paper_value is not None else None,
                    "difference": int(local_value - paper_value) if paper_value is not None else None,
                    "matches_paper": bool(local_value == paper_value) if paper_value is not None else None,
                }
            )
    out = pd.DataFrame.from_records(records)
    results_path = ROOT / "results" / f"table2_graph_check_{args.processed_subdir}.csv"
    out.to_csv(results_path, index=False)
    print(out.to_string(index=False))
    print(f"\nWrote {results_path}")


def graph_counts_for_window(
    frame: pd.DataFrame,
    area_key: str = "area",
    company_key: str = "provider",
    graph_dropout: float = 0.0,
    random_state: int = 7,
    window_id: str = "window",
) -> dict[str, int]:
    n = len(frame)
    if area_key not in frame.columns:
        raise SystemExit(f"Area key {area_key!r} not found in processed data.")
    if company_key not in frame.columns:
        raise SystemExit(f"Company key {company_key!r} not found in processed data.")
    active = frame.index.to_numpy()
    if graph_dropout > 0:
        seed = int.from_bytes(hashlib.blake2b(f"{random_state}:{window_id}:table2".encode("utf-8"), digest_size=8).digest(), "little") % (2**32)
        rng = pd.Series(active).sample(frac=max(0.0, 1.0 - graph_dropout), random_state=seed).to_numpy()
        active = rng
    active_frame = frame.loc[active]
    area_edges = directed_clique_edges(active_frame[area_key])
    company_edges = directed_clique_edges(active_frame[company_key])
    return {
        "area_nodes": n,
        "area_edges": area_edges,
        "company_nodes": n,
        "company_edges": company_edges,
        "double_nodes": 2 * n,
        "double_edges": area_edges + company_edges + 2 * n,
    }


def directed_clique_edges(values: pd.Series) -> int:
    counts = values.astype(str).value_counts()
    return int((counts * (counts - 1)).sum())


def cmd_official_style(args: argparse.Namespace) -> None:
    ensure_dirs(ROOT)
    max_edges = args.max_edges_per_snapshot if args.max_edges_per_snapshot > 0 else None
    metrics = run_official_style_gat_lstm_att_experiment(
        root=ROOT,
        layer_types=args.layers,
        epochs=args.epochs,
        early_stop=args.early_stop,
        random_state=args.random_state,
        dropout_ratio=args.graph_dropout,
        max_edges_per_snapshot=max_edges,
        validation_window=args.validation_window,
        bootstrap_samples=args.bootstrap_samples,
        use_pos_weight=args.use_pos_weight,
        heads=args.heads,
        hidden_channels=args.hidden_channels,
        decoder_hidden=args.decoder_hidden,
        model_dropout=args.model_dropout,
        double_handling=args.double_handling,
        processed_subdir=args.processed_subdir,
        run_tag=args.run_tag,
        area_key=args.area_key,
        company_key=args.company_key,
        selection_metric=args.selection_metric,
        threshold_metric=args.threshold_metric,
        threshold_constraint=args.threshold_constraint,
        negative_sample_ratio=None if args.negative_sample_ratio <= 0 else args.negative_sample_ratio,
        loss_name=args.loss_name,
        focal_gamma=args.focal_gamma,
        focal_alpha=None if args.focal_alpha < 0 else args.focal_alpha,
        class_balance_beta=args.class_balance_beta,
    )
    print(metrics.to_string(index=False))


def cmd_official_dtimer_data(args: argparse.Namespace) -> None:
    ensure_dirs(ROOT)
    report = build_official_dtimer_processed(
        root=ROOT,
        raw_paths=default_raw_paths(ROOT),
        source_subdir=args.source_subdir,
        output_subdir=args.output_subdir,
        vintage=args.vintage,
        area_key=args.area_key,
        company_key=args.company_key,
        random_state=args.random_state,
    )
    print(json.dumps(report, indent=2))


def cmd_table2_subset(args: argparse.Namespace) -> None:
    ensure_dirs(ROOT)
    out = build_table2_subset(
        root=ROOT,
        source_subdir=args.source_subdir,
        output_subdir=args.output_subdir,
        random_state=args.random_state,
        train_count=args.train_count,
        validation_count=args.validation_count,
        test_count=args.test_count,
        train_validation_disjoint=not args.allow_train_validation_overlap,
    )
    print(f"Wrote Table 2 subset data to {out}")


def cmd_all(args: argparse.Namespace) -> None:
    cmd_verify(argparse.Namespace(hash=False))
    cmd_prepare(args)
    cmd_baselines(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="Verify downloaded raw ZIP sizes.")
    verify.add_argument("--hash", action="store_true", help="Also compute MD5 checksums.")
    verify.set_defaults(func=cmd_verify)

    prepare = sub.add_parser("prepare", help="Build processed paper-style window panels.")
    prepare.add_argument("--sample-loans", type=int, default=20_000, help="Loan sample cap. Use 0 for full raw vintages.")
    prepare.add_argument("--chunksize", type=int, default=250_000, help="Performance read chunk size.")
    prepare.add_argument("--random-state", type=int, default=7)
    prepare.add_argument("--processed-subdir", default="processed", help="Subfolder under data/ for processed outputs.")
    prepare.add_argument("--write-performance", action="store_true", help="Also write the retained performance CSV; skipped by default to save disk.")
    prepare.add_argument("--vintages", nargs="+", choices=VINTAGES, default=None, help="Origination vintages to include.")
    prepare.set_defaults(func=cmd_prepare)

    baselines = sub.add_parser("baselines", help="Run local non-GNN baselines.")
    baselines.add_argument("--random-state", type=int, default=7)
    baselines.set_defaults(func=cmd_baselines)

    dymgnn = sub.add_parser("dymgnn", help="Run the paper-style GAT-LSTM-ATT graph experiment.")
    dymgnn.add_argument("--layers", nargs="+", default=["area", "company", "double"], choices=["area", "company", "double"])
    dymgnn.add_argument("--epochs", type=int, default=200)
    dymgnn.add_argument("--early-stop", type=int, default=50)
    dymgnn.add_argument("--graph-dropout", type=float, default=0.5)
    dymgnn.add_argument("--max-edges-per-snapshot", type=int, default=0, help="0 means no cap; positive values sample edges after graph dropout.")
    dymgnn.add_argument("--validation-window", default=None, help="Training window to hold out for validation; default is the last training window.")
    dymgnn.add_argument("--bootstrap-samples", type=int, default=300)
    dymgnn.add_argument("--use-pos-weight", action="store_true", help="Adaptation: use positive-class weighting in BCE loss.")
    dymgnn.add_argument("--random-state", type=int, default=7)
    dymgnn.add_argument("--heads", type=int, default=1, help="GAT attention heads; paper does not disclose this.")
    dymgnn.add_argument(
        "--double-handling",
        default="duplicate",
        choices=["duplicate", "first", "second", "mean-logit"],
        help="How to align double-layer duplicate nodes with one loan-level label.",
    )
    dymgnn.add_argument("--processed-subdir", default="processed", help="Subfolder under data/ containing processed inputs.")
    dymgnn.add_argument("--run-tag", default=None, help="Optional results/dymgnn_<tag> output folder suffix.")
    dymgnn.add_argument("--area-key", default="area", help="Processed column to use for area-layer edges.")
    dymgnn.add_argument("--company-key", default="provider", help="Processed column to use for company-layer edges.")
    dymgnn.set_defaults(func=cmd_dymgnn)

    table2 = sub.add_parser("table2-check", help="Compare processed graph counts against paper Table 2.")
    table2.add_argument("--processed-subdir", default="processed")
    table2.add_argument("--validation-window", default=None)
    table2.add_argument("--area-key", default="area")
    table2.add_argument("--company-key", default="provider")
    table2.add_argument("--graph-dropout", type=float, default=0.0, help="Optional deterministic one-snapshot node isolation for edge counts.")
    table2.add_argument("--random-state", type=int, default=7)
    table2.set_defaults(func=cmd_table2_check)

    official_style = sub.add_parser("official-style", help="Run the executable reconstruction of the official GAT-LSTM-ATT cell.")
    official_style.add_argument("--layers", nargs="+", default=["area", "company", "double"], choices=["area", "company", "double"])
    official_style.add_argument("--epochs", type=int, default=200)
    official_style.add_argument("--early-stop", type=int, default=50)
    official_style.add_argument("--graph-dropout", type=float, default=0.5)
    official_style.add_argument("--max-edges-per-snapshot", type=int, default=0, help="0 means no cap; positive values sample edges after graph dropout.")
    official_style.add_argument("--validation-window", default=None, help="Training window to hold out for validation; default is the last training window.")
    official_style.add_argument("--bootstrap-samples", type=int, default=300)
    official_style.add_argument("--use-pos-weight", action="store_true", help="Adaptation: use positive-class weighting in BCE loss.")
    official_style.add_argument("--random-state", type=int, default=7)
    official_style.add_argument("--heads", type=int, default=1, help="GAT attention heads; paper does not disclose this.")
    official_style.add_argument("--hidden-channels", type=int, default=20)
    official_style.add_argument("--decoder-hidden", type=int, default=10)
    official_style.add_argument("--model-dropout", type=float, default=0.5)
    official_style.add_argument(
        "--double-handling",
        default="duplicate",
        choices=["duplicate", "first", "second", "mean-logit"],
        help="How to align double-layer duplicate nodes with one loan-level label.",
    )
    official_style.add_argument("--processed-subdir", default="processed", help="Subfolder under data/ containing processed inputs.")
    official_style.add_argument("--run-tag", default=None, help="Optional results/official_style_<tag> output folder suffix.")
    official_style.add_argument("--area-key", default="area", help="Processed column to use for area-layer edges.")
    official_style.add_argument("--company-key", default="provider", help="Processed column to use for company-layer edges.")
    official_style.add_argument(
        "--selection-metric",
        default="auc",
        choices=["auc", "auprc", "f1", "precision", "recall", "mcc", "gmean", "loss"],
        help="Validation metric used to choose the best epoch.",
    )
    official_style.add_argument(
        "--threshold-metric",
        default="f1",
        choices=["f1", "precision", "recall", "mcc", "gmean", "prior", "fixed_0_5"],
        help="Validation metric used to choose the test decision threshold.",
    )
    official_style.add_argument(
        "--threshold-constraint",
        action="store_true",
        help="Apply the Leevy et al. TPR >= TNR constraint during threshold optimization.",
    )
    official_style.add_argument(
        "--negative-sample-ratio",
        type=float,
        default=0.0,
        help="Loss-level random undersampling ratio: keep all positives and this many negatives per positive. 0 disables it.",
    )
    official_style.add_argument(
        "--loss-name",
        default="bce",
        choices=["bce", "pos_weight", "focal", "class_balanced"],
        help="Training loss for imbalance-focused experiments.",
    )
    official_style.add_argument("--focal-gamma", type=float, default=2.0)
    official_style.add_argument("--focal-alpha", type=float, default=-1.0, help="Focal positive alpha; negative value disables alpha weighting.")
    official_style.add_argument("--class-balance-beta", type=float, default=0.9999)
    official_style.set_defaults(func=cmd_official_style)

    official_dtimer = sub.add_parser(
        "official-dtimer-data",
        help="Build a d_timer-label processed dataset matching the historical official graph notebooks.",
    )
    official_dtimer.add_argument("--source-subdir", default="processed_2009Q4_connectors")
    official_dtimer.add_argument("--output-subdir", default="processed_2009Q4_dtimer_official")
    official_dtimer.add_argument("--vintage", choices=VINTAGES, default="2009Q4")
    official_dtimer.add_argument("--area-key", default="area_zip3")
    official_dtimer.add_argument("--company-key", default="company_servicer_msa")
    official_dtimer.add_argument("--random-state", type=int, default=7)
    official_dtimer.set_defaults(func=cmd_official_dtimer_data)

    table2_subset = sub.add_parser(
        "table2-subset",
        help="Create a Table-2-sized processed folder from an existing processed panel.",
    )
    table2_subset.add_argument("--source-subdir", default="processed_500k_2009_2010")
    table2_subset.add_argument("--output-subdir", default="processed_table2_subset")
    table2_subset.add_argument("--random-state", type=int, default=7)
    table2_subset.add_argument("--train-count", type=int, default=148_520)
    table2_subset.add_argument("--validation-count", type=int, default=82_180)
    table2_subset.add_argument("--test-count", type=int, default=96_490)
    table2_subset.add_argument(
        "--allow-train-validation-overlap",
        action="store_true",
        help="Permit validation loans to overlap training loans if the source pool is too small.",
    )
    table2_subset.set_defaults(func=cmd_table2_subset)

    all_cmd = sub.add_parser("all", help="Verify, prepare, and run baselines.")
    all_cmd.add_argument("--sample-loans", type=int, default=20_000)
    all_cmd.add_argument("--chunksize", type=int, default=250_000)
    all_cmd.add_argument("--random-state", type=int, default=7)
    all_cmd.add_argument("--processed-subdir", default="processed")
    all_cmd.set_defaults(func=cmd_all)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
