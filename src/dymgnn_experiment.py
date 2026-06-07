"""Paper-style DYMGNN experiments with PyTorch Geometric.

This module implements the closest local version of the paper's best model:
GAT topological embedding, LSTM temporal embedding, soft temporal attention,
and the two-layer decoder shown in the paper.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv

from .schema import BEHAVIOR_FEATURES, STATIC_FEATURES


NODE_FEATURES = [*STATIC_FEATURES, *BEHAVIOR_FEATURES]
PAPER_GAT_LSTM_ATT_TARGETS = {
    "area": {"paper_auc": 0.810, "paper_f1": 0.849},
    "company": {"paper_auc": 0.808, "paper_f1": 0.846},
    "double": {"paper_auc": 0.812, "paper_f1": 0.851},
}


@dataclass
class RawWindow:
    window_id: str
    split: str
    ids: np.ndarray
    x_seq: np.ndarray
    y: np.ndarray
    area: np.ndarray
    provider: np.ndarray
    area_key: str
    company_key: str


@dataclass
class GraphWindow:
    window_id: str
    split: str
    ids: np.ndarray
    x_seq: torch.Tensor
    y_loss: torch.Tensor
    y_loan: np.ndarray
    original_n: int
    edge_indices: list[torch.Tensor]
    edge_counts: list[int]


class GATLSTMAttention(nn.Module):
    """GAT-LSTM-ATT encoder plus the paper's compact feed-forward decoder."""

    def __init__(
        self,
        in_channels: int,
        gnn_hidden: int = 20,
        rnn_hidden: int = 20,
        decoder_hidden: int = 10,
        heads: int = 1,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.gat = GATConv(
            in_channels=in_channels,
            out_channels=gnn_hidden,
            heads=heads,
            concat=False,
            dropout=0.0,
            add_self_loops=True,
        )
        self.rnn = nn.LSTM(input_size=gnn_hidden, hidden_size=rnn_hidden, batch_first=True)
        self.att_proj = nn.Linear(rnn_hidden, rnn_hidden)
        self.att_vector = nn.Linear(rnn_hidden, 1, bias=False)
        self.decoder = nn.Sequential(
            nn.Linear(rnn_hidden, decoder_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(decoder_hidden, 1),
        )

    def forward(self, x_seq: torch.Tensor, edge_indices: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        topo_embeddings = []
        for t in range(x_seq.shape[0]):
            z_t = self.gat(x_seq[t], edge_indices[t])
            topo_embeddings.append(F.elu(z_t))

        z_seq = torch.stack(topo_embeddings, dim=1)
        hidden_seq, _ = self.rnn(z_seq)
        scores = self.att_vector(torch.tanh(self.att_proj(hidden_seq))).squeeze(-1)
        beta = torch.softmax(scores, dim=1)
        attended = torch.sum(hidden_seq * beta.unsqueeze(-1), dim=1)
        logits = self.decoder(attended).squeeze(-1)
        return logits, beta


def run_gat_lstm_att_experiment(
    root: Path,
    layer_types: list[str],
    epochs: int = 200,
    early_stop: int = 50,
    random_state: int = 7,
    dropout_ratio: float = 0.5,
    max_edges_per_snapshot: int | None = None,
    validation_window: str | None = None,
    bootstrap_samples: int = 300,
    use_pos_weight: bool = False,
    heads: int = 1,
    double_handling: str = "duplicate",
    processed_subdir: str = "processed",
    run_tag: str | None = None,
    area_key: str = "area",
    company_key: str = "provider",
) -> pd.DataFrame:
    """Train and evaluate GAT-LSTM-ATT on requested graph layers."""

    set_global_seed(random_state)
    processed = root / "data" / processed_subdir
    panel_path = processed / "window_panel.csv"
    snapshots_path = processed / "snapshot_panel.csv"
    if not panel_path.exists() or not snapshots_path.exists():
        raise FileNotFoundError("Missing processed data. Run `python run_replication.py prepare` first.")

    panel = pd.read_csv(panel_path)
    snapshots = pd.read_csv(snapshots_path)
    val_window = resolve_validation_window(panel, validation_window)
    raw_windows, scaler_report = build_raw_windows(panel, snapshots, val_window, area_key=area_key, company_key=company_key)

    output_name = "dymgnn" if not run_tag else f"dymgnn_{sanitize_tag(run_tag)}"
    output_dir = root / "results" / output_name
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    metrics_records: list[dict[str, object]] = []
    probability_frames: list[pd.DataFrame] = []
    attention_frames: list[pd.DataFrame] = []
    training_histories: dict[str, list[dict[str, float]]] = {}
    graph_records: list[dict[str, object]] = []

    for layer_type in layer_types:
        print(f"\n=== Training GAT-LSTM-ATT on {layer_type} layer ===")
        windows, graph_summary = build_graph_windows(
            raw_windows=raw_windows,
            layer_type=layer_type,
            dropout_ratio=dropout_ratio,
            max_edges_per_snapshot=max_edges_per_snapshot,
            random_state=random_state,
        )
        graph_records.extend(graph_summary)

        result = train_layer_model(
            windows=windows,
            layer_type=layer_type,
            epochs=epochs,
            early_stop=early_stop,
            random_state=random_state,
            bootstrap_samples=bootstrap_samples,
            use_pos_weight=use_pos_weight,
            heads=heads,
            double_handling=double_handling,
        )
        metrics_records.append(result["metrics"])
        probability_frames.append(result["probabilities"])
        attention_frames.append(result["attention"])
        training_histories[layer_type] = result["history"]

        del windows
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = pd.DataFrame.from_records(metrics_records)
    probabilities = pd.concat(probability_frames, ignore_index=True) if probability_frames else pd.DataFrame()
    attention = pd.concat(attention_frames, ignore_index=True) if attention_frames else pd.DataFrame()
    graph_summary_df = pd.DataFrame.from_records(graph_records)

    metrics.to_csv(output_dir / "gat_lstm_att_metrics.csv", index=False)
    probabilities.to_csv(output_dir / "gat_lstm_att_probabilities.csv", index=False)
    attention.to_csv(output_dir / "gat_lstm_att_attention.csv", index=False)
    graph_summary_df.to_csv(output_dir / "gat_lstm_att_graph_summary.csv", index=False)
    (output_dir / "gat_lstm_att_training_history.json").write_text(
        json.dumps(training_histories, indent=2),
        encoding="utf-8",
    )
    write_experiment_report(
        root=root,
        metrics=metrics,
        scaler_report=scaler_report,
        val_window=val_window,
        layer_types=layer_types,
        epochs=epochs,
        early_stop=early_stop,
        dropout_ratio=dropout_ratio,
        max_edges_per_snapshot=max_edges_per_snapshot,
        use_pos_weight=use_pos_weight,
        heads=heads,
        double_handling=double_handling,
        processed_subdir=processed_subdir,
        output_dir=output_dir,
        area_key=area_key,
        company_key=company_key,
    )
    make_figures(metrics, probabilities, attention, figure_dir)
    return metrics


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_validation_window(panel: pd.DataFrame, requested: str | None) -> str:
    train_windows = sorted(panel.loc[panel["split"].eq("train"), "window_id"].unique())
    validation_windows = sorted(panel.loc[panel["split"].eq("validation"), "window_id"].unique())
    if requested:
        valid_windows = set(train_windows) | set(validation_windows)
        if requested not in valid_windows:
            raise ValueError(f"Validation window {requested} is not present as a train or validation window.")
        return requested
    if validation_windows:
        return validation_windows[-1]
    if not train_windows:
        raise ValueError("No training windows found.")
    return train_windows[-1]


def build_raw_windows(
    panel: pd.DataFrame,
    snapshots: pd.DataFrame,
    val_window: str,
    area_key: str = "area",
    company_key: str = "provider",
) -> tuple[list[RawWindow], dict[str, object]]:
    panel = panel.copy()
    snapshots = snapshots.copy()
    for key in [area_key, company_key]:
        if key not in panel.columns:
            raise ValueError(f"Connector column {key!r} is not present in processed window_panel.csv.")
    extra_static_features = sorted(column for column in panel.columns if column.startswith("te_"))
    static_features = [*STATIC_FEATURES, *extra_static_features]
    node_features = [*static_features, *BEHAVIOR_FEATURES]
    for column in [*node_features, "default"]:
        if column in panel.columns:
            panel[column] = pd.to_numeric(panel[column], errors="coerce")
    for column in BEHAVIOR_FEATURES:
        snapshots[column] = pd.to_numeric(snapshots[column], errors="coerce")

    raw_windows: list[RawWindow] = []
    for window_id in sorted(panel["window_id"].unique(), key=window_sort_key):
        frame = panel[panel["window_id"].eq(window_id)].sort_values("id_loan").reset_index(drop=True)
        split = str(frame["split"].iloc[0])
        if window_id == val_window:
            split = "validation"

        ids = frame["id_loan"].astype(str).to_numpy()
        static = frame[static_features].astype(float).reset_index(drop=True)
        window_snaps = snapshots[snapshots["window_id"].eq(window_id)].copy()
        months = sorted(window_snaps["svcg_cycle"].unique())
        if len(months) != 6:
            raise ValueError(f"{window_id} has {len(months)} snapshots; expected 6.")

        seq_frames = []
        for month in months:
            behavior = (
                window_snaps[window_snaps["svcg_cycle"].eq(month)]
                .set_index("id_loan")
                .reindex(ids)[BEHAVIOR_FEATURES]
                .reset_index(drop=True)
                .astype(float)
            )
            seq_frames.append(pd.concat([static, behavior], axis=1)[node_features].to_numpy(dtype=np.float32))

        raw_windows.append(
            RawWindow(
                window_id=window_id,
                split=split,
                ids=ids,
                x_seq=np.stack(seq_frames, axis=0),
                y=frame["default"].astype(int).to_numpy(dtype=np.float32),
                area=frame[area_key].astype(str).to_numpy(),
                provider=frame[company_key].astype(str).to_numpy(),
                area_key=area_key,
                company_key=company_key,
            )
        )

    train_matrix = np.concatenate(
        [window.x_seq.reshape(-1, len(node_features)) for window in raw_windows if window.split == "train"],
        axis=0,
    )
    lower = np.nanquantile(train_matrix, 0.01, axis=0)
    upper = np.nanquantile(train_matrix, 0.99, axis=0)
    train_matrix = np.clip(train_matrix, lower, upper)

    for window in raw_windows:
        window.x_seq = np.clip(window.x_seq, lower, upper).astype(np.float32)

    imputer = SimpleImputer(strategy="median")
    scaler = MinMaxScaler()
    scaler.fit(imputer.fit_transform(train_matrix))

    for window in raw_windows:
        shape = window.x_seq.shape
        scaled = scaler.transform(imputer.transform(window.x_seq.reshape(-1, shape[-1]))).reshape(shape)
        window.x_seq = scaled.astype(np.float32)

    scaler_report = {
        "feature_order": node_features,
        "winsorization": "1st/99th percentile caps fitted on training windows only",
        "winsorization_lower": {feature: float(value) for feature, value in zip(node_features, lower)},
        "winsorization_upper": {feature: float(value) for feature, value in zip(node_features, upper)},
        "scaling": "SimpleImputer(median) + MinMaxScaler fitted on winsorized training windows only",
        "validation_window": val_window,
        "area_key": area_key,
        "company_key": company_key,
        "extra_static_features": extra_static_features,
    }
    return raw_windows, scaler_report


def build_graph_windows(
    raw_windows: list[RawWindow],
    layer_type: str,
    dropout_ratio: float,
    max_edges_per_snapshot: int | None,
    random_state: int,
) -> tuple[list[GraphWindow], list[dict[str, object]]]:
    if layer_type not in {"area", "company", "double"}:
        raise ValueError("layer_type must be one of: area, company, double.")

    windows: list[GraphWindow] = []
    graph_records: list[dict[str, object]] = []
    for raw in raw_windows:
        original_n = len(raw.ids)
        if layer_type == "double":
            x_seq = np.concatenate([raw.x_seq, raw.x_seq], axis=1)
            y_loss = np.concatenate([raw.y, raw.y])
        else:
            x_seq = raw.x_seq
            y_loss = raw.y

        edge_indices: list[torch.Tensor] = []
        edge_counts: list[int] = []
        for timestamp in range(x_seq.shape[0]):
            edge_index = build_snapshot_edges(
                raw=raw,
                layer_type=layer_type,
                timestamp=timestamp,
                dropout_ratio=dropout_ratio,
                max_edges_per_snapshot=max_edges_per_snapshot,
                random_state=random_state,
            )
            edge_indices.append(torch.from_numpy(edge_index).long())
            edge_counts.append(int(edge_index.shape[1]))
            graph_records.append(
                {
                    "layer_type": layer_type,
                    "window_id": raw.window_id,
                    "split": raw.split,
                    "timestamp": timestamp + 1,
                    "nodes": int(x_seq.shape[1]),
                    "original_loans": int(original_n),
                    "edges_after_dropout": int(edge_index.shape[1]),
                    "max_edges_per_snapshot": max_edges_per_snapshot or "",
                    "area_key": raw.area_key,
                    "company_key": raw.company_key,
                }
            )

        windows.append(
            GraphWindow(
                window_id=raw.window_id,
                split=raw.split,
                ids=raw.ids,
                x_seq=torch.from_numpy(x_seq).float(),
                y_loss=torch.from_numpy(y_loss).float(),
                y_loan=raw.y.astype(int),
                original_n=original_n,
                edge_indices=edge_indices,
                edge_counts=edge_counts,
            )
        )
    return windows, graph_records


def build_snapshot_edges(
    raw: RawWindow,
    layer_type: str,
    timestamp: int,
    dropout_ratio: float,
    max_edges_per_snapshot: int | None,
    random_state: int,
) -> np.ndarray:
    n = len(raw.ids)
    rng = np.random.default_rng(stable_seed(f"{raw.window_id}:{layer_type}:{timestamp}", random_state))
    isolate_count = int(math.floor(dropout_ratio * n))
    isolated = set(rng.choice(np.arange(n), size=isolate_count, replace=False).tolist()) if isolate_count else set()
    active = np.array([idx for idx in range(n) if idx not in isolated], dtype=np.int64)

    pieces: list[np.ndarray] = []
    if layer_type == "area":
        pieces.append(clique_edges_for_groups(raw.area, active, offset=0, max_edges=max_edges_per_snapshot, rng=rng))
    elif layer_type == "company":
        pieces.append(clique_edges_for_groups(raw.provider, active, offset=0, max_edges=max_edges_per_snapshot, rng=rng))
    else:
        twin_edges = (
            np.vstack(
                [
                    np.concatenate([active, active + n]),
                    np.concatenate([active + n, active]),
                ]
            )
            if active.size
            else np.empty((2, 0), dtype=np.int64)
        )
        if max_edges_per_snapshot and twin_edges.shape[1] >= max_edges_per_snapshot:
            keep = rng.choice(twin_edges.shape[1], size=max_edges_per_snapshot, replace=False)
            pieces.append(twin_edges[:, keep])
        else:
            remaining = None if max_edges_per_snapshot is None else max_edges_per_snapshot - twin_edges.shape[1]
            area_cap = None if remaining is None else max(0, remaining // 2)
            company_cap = None if remaining is None else max(0, remaining - area_cap)
            pieces.append(clique_edges_for_groups(raw.area, active, offset=0, max_edges=area_cap, rng=rng))
            pieces.append(clique_edges_for_groups(raw.provider, active, offset=n, max_edges=company_cap, rng=rng))
            pieces.append(twin_edges)

    edges = np.concatenate([piece for piece in pieces if piece.size], axis=1) if any(piece.size for piece in pieces) else np.empty((2, 0), dtype=np.int64)
    if max_edges_per_snapshot and edges.shape[1] > max_edges_per_snapshot:
        keep = rng.choice(edges.shape[1], size=max_edges_per_snapshot, replace=False)
        edges = edges[:, keep]
    return edges.astype(np.int64, copy=False)


def clique_edges_for_groups(
    keys: np.ndarray,
    active_indices: np.ndarray,
    offset: int,
    max_edges: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if active_indices.size < 2:
        return np.empty((2, 0), dtype=np.int64)
    frame = pd.DataFrame({"idx": active_indices, "key": keys[active_indices]})
    groups: list[np.ndarray] = []
    counts: list[int] = []
    for _, group in frame.groupby("key", sort=False):
        members = group["idx"].to_numpy(dtype=np.int64) + offset
        if len(members) < 2:
            continue
        groups.append(members)
        counts.append(int(len(members) * (len(members) - 1)))

    if not groups:
        return np.empty((2, 0), dtype=np.int64)

    total_edges = int(sum(counts))
    if max_edges is not None and max_edges <= 0:
        return np.empty((2, 0), dtype=np.int64)
    if max_edges is not None and total_edges > max_edges:
        if rng is None:
            rng = np.random.default_rng(0)
        draws = np.sort(rng.choice(total_edges, size=max_edges, replace=False))
        cumulative = np.cumsum(np.array(counts, dtype=np.int64))
        group_pos = np.searchsorted(cumulative, draws, side="right")
        starts = np.concatenate([[0], cumulative[:-1]])
        pieces: list[np.ndarray] = []
        for pos in np.unique(group_pos):
            members = groups[int(pos)]
            m = len(members)
            local = draws[group_pos == pos] - starts[int(pos)]
            src_pos = local // (m - 1)
            dst_pos = local % (m - 1)
            dst_pos = dst_pos + (dst_pos >= src_pos)
            pieces.append(np.vstack([members[src_pos], members[dst_pos]]))
        return np.concatenate(pieces, axis=1) if pieces else np.empty((2, 0), dtype=np.int64)

    pieces = []
    for members in groups:
        src = np.repeat(members, len(members))
        dst = np.tile(members, len(members))
        mask = src != dst
        pieces.append(np.vstack([src[mask], dst[mask]]))
    return np.concatenate(pieces, axis=1)


def train_layer_model(
    windows: list[GraphWindow],
    layer_type: str,
    epochs: int,
    early_stop: int,
    random_state: int,
    bootstrap_samples: int,
    use_pos_weight: bool,
    heads: int,
    double_handling: str,
) -> dict[str, object]:
    train_windows = [window for window in windows if window.split == "train"]
    val_windows = [window for window in windows if window.split == "validation"]
    test_windows = [window for window in windows if window.split == "test"]
    if not train_windows or not val_windows or not test_windows:
        raise ValueError("Need train, validation, and test windows for the DYMGNN experiment.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GATLSTMAttention(in_channels=int(windows[0].x_seq.shape[-1]), heads=heads).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    if use_pos_weight:
        y_train = torch.cat([window.y_loss for window in train_windows])
        pos = torch.sum(y_train == 1).item()
        neg = torch.sum(y_train == 0).item()
        pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        loss_fn = nn.BCEWithLogitsLoss()

    best_score = -np.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_nodes = 0
        for window in train_windows:
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(window.x_seq.to(device), [edge.to(device) for edge in window.edge_indices])
            loss_logits, y = loss_inputs_for_window(logits, window, double_handling, device)
            loss = loss_fn(loss_logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(y)
            total_nodes += len(y)

        val_predictions = predict_windows(model, val_windows, device, double_handling=double_handling)
        val_loss = compute_validation_loss(val_predictions, loss_fn, device)
        val_auc = safe_auc(val_predictions["default"].to_numpy(), val_predictions["probability"].to_numpy())
        val_f1_threshold, val_f1 = best_f1_threshold(
            val_predictions["default"].to_numpy(),
            val_predictions["probability"].to_numpy(),
        )
        score = val_auc if not np.isnan(val_auc) else -val_loss
        row = {
            "epoch": float(epoch),
            "train_loss": total_loss / max(total_nodes, 1),
            "validation_loss": val_loss,
            "validation_auc": float(val_auc) if not np.isnan(val_auc) else np.nan,
            "validation_f1": float(val_f1),
            "validation_threshold": float(val_f1_threshold),
        }
        history.append(row)
        print(
            f"{layer_type} epoch {epoch:03d}: "
            f"train_loss={row['train_loss']:.4f} "
            f"val_auc={row['validation_auc']:.4f} "
            f"val_f1={row['validation_f1']:.4f}"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= early_stop:
            print(f"{layer_type}: early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    val_predictions = predict_windows(model, val_windows, device, double_handling=double_handling)
    threshold, _ = best_f1_threshold(val_predictions["default"].to_numpy(), val_predictions["probability"].to_numpy())
    test_predictions = predict_windows(model, test_windows, device, double_handling=double_handling)
    test_predictions["prediction"] = (test_predictions["probability"] >= threshold).astype(int)
    test_predictions.insert(0, "layer_type", layer_type)

    metrics = metrics_record(
        layer_type=layer_type,
        predictions=test_predictions,
        threshold=threshold,
        best_epoch=best_epoch,
        runtime_seconds=time.perf_counter() - started,
        bootstrap_samples=bootstrap_samples,
        random_state=random_state,
    )
    metrics["heads"] = int(heads)
    metrics["double_handling"] = double_handling
    attention = collect_attention(model, [*val_windows, *test_windows], layer_type, device)
    return {
        "metrics": metrics,
        "probabilities": test_predictions,
        "attention": attention,
        "history": history,
    }


def loss_inputs_for_window(
    logits: torch.Tensor,
    window: GraphWindow,
    double_handling: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(logits) == window.original_n * 2:
        y_loan = torch.as_tensor(window.y_loan, dtype=torch.float32, device=device)
        if double_handling == "first":
            return logits[: window.original_n], y_loan
        if double_handling == "second":
            return logits[window.original_n :], y_loan
        if double_handling == "mean-logit":
            return (logits[: window.original_n] + logits[window.original_n :]) / 2.0, y_loan
        if double_handling != "duplicate":
            raise ValueError("double_handling must be one of: duplicate, first, second, mean-logit.")
    return logits, window.y_loss.to(device)


def predict_windows(
    model: nn.Module,
    windows: Iterable[GraphWindow],
    device: torch.device,
    double_handling: str = "duplicate",
) -> pd.DataFrame:
    model.eval()
    records: list[pd.DataFrame] = []
    with torch.no_grad():
        for window in windows:
            logits, _ = model(window.x_seq.to(device), [edge.to(device) for edge in window.edge_indices])
            loan_prob = loan_probabilities_from_logits(logits, window, double_handling)
            records.append(
                pd.DataFrame(
                    {
                        "window_id": window.window_id,
                        "id_loan": window.ids,
                        "default": window.y_loan.astype(int),
                        "probability": loan_prob,
                    }
                )
            )
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


def loan_probabilities_from_logits(logits: torch.Tensor, window: GraphWindow, double_handling: str) -> np.ndarray:
    if len(logits) == window.original_n * 2:
        if double_handling == "first":
            return torch.sigmoid(logits[: window.original_n]).detach().cpu().numpy()
        if double_handling == "second":
            return torch.sigmoid(logits[window.original_n :]).detach().cpu().numpy()
        if double_handling == "mean-logit":
            loan_logits = (logits[: window.original_n] + logits[window.original_n :]) / 2.0
            return torch.sigmoid(loan_logits).detach().cpu().numpy()
        if double_handling != "duplicate":
            raise ValueError("double_handling must be one of: duplicate, first, second, mean-logit.")
        probabilities = torch.sigmoid(logits).detach().cpu().numpy()
        return (probabilities[: window.original_n] + probabilities[window.original_n :]) / 2.0
    return torch.sigmoid(logits).detach().cpu().numpy()


def compute_validation_loss(predictions: pd.DataFrame, loss_fn: nn.Module, device: torch.device) -> float:
    logits = torch.logit(
        torch.tensor(predictions["probability"].to_numpy(dtype=np.float32), device=device).clamp(1e-6, 1 - 1e-6)
    )
    y = torch.tensor(predictions["default"].to_numpy(dtype=np.float32), device=device)
    return float(loss_fn(logits, y).detach().cpu())


def collect_attention(model: nn.Module, windows: Iterable[GraphWindow], layer_type: str, device: torch.device) -> pd.DataFrame:
    model.eval()
    records: list[dict[str, object]] = []
    with torch.no_grad():
        for window in windows:
            _, beta = model(window.x_seq.to(device), [edge.to(device) for edge in window.edge_indices])
            beta_np = beta.detach().cpu().numpy()
            if beta_np.shape[0] == window.original_n * 2:
                beta_np = (beta_np[: window.original_n] + beta_np[window.original_n :]) / 2.0
            means = beta_np.mean(axis=0)
            for timestamp, score in enumerate(means, start=1):
                records.append(
                    {
                        "layer_type": layer_type,
                        "window_id": window.window_id,
                        "split": window.split,
                        "timestamp": timestamp,
                        "attention_score": float(score),
                    }
                )
    return pd.DataFrame.from_records(records)


def metrics_record(
    layer_type: str,
    predictions: pd.DataFrame,
    threshold: float,
    best_epoch: int,
    runtime_seconds: float,
    bootstrap_samples: int,
    random_state: int,
) -> dict[str, object]:
    y = predictions["default"].to_numpy(dtype=int)
    proba = predictions["probability"].to_numpy(dtype=float)
    pred = predictions["prediction"].to_numpy(dtype=int)
    pred_05 = (proba >= 0.5).astype(int)
    auc = safe_auc(y, proba)
    f1_binary = f1_score(y, pred, zero_division=0)
    f1_nondefault = f1_score(y, pred, pos_label=0, zero_division=0)
    f1_macro = f1_score(y, pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y, pred, average="weighted", zero_division=0)
    auc_ci, f1_ci = bootstrap_auc_f1_ci(y, proba, threshold, bootstrap_samples, random_state)
    target = PAPER_GAT_LSTM_ATT_TARGETS.get(layer_type, {})
    return {
        "model": "GAT-LSTM-ATT",
        "layer_type": layer_type,
        "threshold": float(threshold),
        "auc": float(auc) if not np.isnan(auc) else np.nan,
        "auc_ci95_halfwidth": auc_ci,
        "paper_auc": target.get("paper_auc", np.nan),
        "auc_minus_paper": float(auc - target["paper_auc"]) if target and not np.isnan(auc) else np.nan,
        "average_precision": average_precision_score(y, proba) if len(np.unique(y)) > 1 else np.nan,
        "f1_binary": float(f1_binary),
        "f1_binary_ci95_halfwidth": f1_ci,
        "f1_default": float(f1_binary),
        "f1_default_ci95_halfwidth": f1_ci,
        "f1_nondefault": float(f1_nondefault),
        "f1_macro": float(f1_macro),
        "f1_micro": f1_score(y, pred, average="micro", zero_division=0),
        "f1_weighted": float(f1_weighted),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else np.nan,
        "f1_default_at_0_5": f1_score(y, pred_05, zero_division=0),
        "f1_nondefault_at_0_5": f1_score(y, pred_05, pos_label=0, zero_division=0),
        "f1_macro_at_0_5": f1_score(y, pred_05, average="macro", zero_division=0),
        "f1_micro_at_0_5": f1_score(y, pred_05, average="micro", zero_division=0),
        "f1_weighted_at_0_5": f1_score(y, pred_05, average="weighted", zero_division=0),
        "accuracy_at_0_5": accuracy_score(y, pred_05),
        "paper_f1": target.get("paper_f1", np.nan),
        "f1_binary_minus_paper": float(f1_binary - target["paper_f1"]) if target else np.nan,
        "f1_default_minus_paper": float(f1_binary - target["paper_f1"]) if target else np.nan,
        "f1_macro_minus_paper": float(f1_macro - target["paper_f1"]) if target else np.nan,
        "f1_weighted_minus_paper": float(f1_weighted - target["paper_f1"]) if target else np.nan,
        "precision_binary": precision_score(y, pred, zero_division=0),
        "recall_binary": recall_score(y, pred, zero_division=0),
        "positive_rate_actual": float(np.mean(y)),
        "positive_rate_predicted": float(np.mean(pred)),
        "best_epoch": int(best_epoch),
        "runtime_seconds": float(runtime_seconds),
    }


def best_f1_threshold(y: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y)) < 2:
        return 0.5, 0.0
    thresholds = np.linspace(0.01, 0.99, 99)
    scores = np.array([f1_score(y, proba >= threshold, zero_division=0) for threshold in thresholds])
    idx = int(np.argmax(scores))
    return float(thresholds[idx]), float(scores[idx])


def safe_auc(y: np.ndarray, proba: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, proba))


def bootstrap_auc_f1_ci(
    y: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    samples: int,
    random_state: int,
) -> tuple[float, float]:
    if samples <= 0 or len(y) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(random_state)
    auc_values: list[float] = []
    f1_values: list[float] = []
    for _ in range(samples):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) > 1:
            auc_values.append(float(roc_auc_score(y[idx], proba[idx])))
        f1_values.append(float(f1_score(y[idx], proba[idx] >= threshold, zero_division=0)))
    auc_half = percentile_halfwidth(auc_values)
    f1_half = percentile_halfwidth(f1_values)
    return auc_half, f1_half


def percentile_halfwidth(values: list[float]) -> float:
    if not values:
        return np.nan
    low, high = np.percentile(values, [2.5, 97.5])
    return float((high - low) / 2.0)


def make_figures(metrics: pd.DataFrame, probabilities: pd.DataFrame, attention: pd.DataFrame, figure_dir: Path) -> None:
    if metrics.empty:
        return

    plot_metrics(metrics, figure_dir / "dymgnn_gat_lstm_att_metrics_vs_paper.png")
    if not attention.empty:
        plot_attention(attention, figure_dir / "dymgnn_gat_lstm_att_attention.png")
    if not probabilities.empty:
        plot_roc(probabilities, figure_dir / "dymgnn_gat_lstm_att_roc.png")


def plot_metrics(metrics: pd.DataFrame, path: Path) -> None:
    layers = metrics["layer_type"].tolist()
    x = np.arange(len(layers))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 1.5 * width, metrics["auc"], width, label="Local AUC", color="#31688e")
    ax.bar(x - 0.5 * width, metrics["paper_auc"], width, label="Paper AUC", color="#35b779")
    local_f1 = metrics["f1_default"] if "f1_default" in metrics.columns else metrics["f1_binary"]
    ax.bar(x + 0.5 * width, local_f1, width, label="Local default-F1", color="#f8961e")
    ax.bar(x + 1.5 * width, metrics["paper_f1"], width, label="Paper F1", color="#d43d51")
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("GAT-LSTM-ATT Local Sample vs Paper Targets")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_attention(attention: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for layer_type, group in attention.groupby("layer_type"):
        means = group.groupby("timestamp")["attention_score"].mean()
        ax.plot(means.index, means.values, marker="o", label=layer_type)
    ax.set_xticks(range(1, 7))
    ax.set_ylim(0, max(0.25, attention["attention_score"].max() * 1.15))
    ax.set_xlabel("Timestamp in six-month window")
    ax.set_ylabel("Mean normalized attention")
    ax.set_title("Temporal Attention Scores")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_roc(probabilities: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for layer_type, group in probabilities.groupby("layer_type"):
        y = group["default"].to_numpy(dtype=int)
        proba = group["probability"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, proba)
        ax.plot(fpr, tpr, label=f"{layer_type} AUC={roc_auc_score(y, proba):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("GAT-LSTM-ATT Test ROC")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_experiment_report(
    root: Path,
    metrics: pd.DataFrame,
    scaler_report: dict[str, object],
    val_window: str,
    layer_types: list[str],
    epochs: int,
    early_stop: int,
    dropout_ratio: float,
    max_edges_per_snapshot: int | None,
    use_pos_weight: bool,
    heads: int,
    double_handling: str,
    processed_subdir: str,
    output_dir: Path,
    area_key: str,
    company_key: str,
) -> None:
    report = {
        "experiment": "GAT-LSTM-ATT dynamic graph replication",
        "paper_alignment": {
            "origination_vintages": "2009 and 2010, inherited from processed data",
            "snapshots_per_window": 6,
            "training_windows": "train_01 through train_12",
            "validation_window": val_window,
            "test_window": "test_01",
            "graph_dropout": f"Deterministic random isolation of {dropout_ratio:.0%} of loans per snapshot",
            "topological_encoder": "GATConv",
            "temporal_encoder": "LSTM",
            "attention": "Soft temporal attention over the six LSTM hidden states",
            "decoder": "Dense 20->10, ReLU, Dropout 0.5, Dense 10->1, sigmoid at inference",
            "gat_heads": heads,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "loss": "BCEWithLogitsLoss" + (" with positive-class weighting" if use_pos_weight else " without class weighting"),
            "double_handling": double_handling,
            "area_key": area_key,
            "company_key": company_key,
        },
        "local_adaptations": [
            "The paper reports a validation dataset but does not state validation dates; this run holds out the last training window for validation.",
            "Double-layer handling is configurable because the public code writes one loan-level label vector while the double-layer graph has two node copies.",
        ],
        "capacity_controls": {
            "layer_types": layer_types,
            "epochs_requested": epochs,
            "early_stop": early_stop,
            "max_edges_per_snapshot": max_edges_per_snapshot,
        },
        "processed_subdir": processed_subdir,
        "preprocessing": scaler_report,
        "metrics": metrics.to_dict("records"),
    }
    out = output_dir / "gat_lstm_att_experiment_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")


def window_sort_key(window_id: str) -> tuple[int, int]:
    prefix, _, number = window_id.partition("_")
    return (0 if prefix == "train" else 1, int(number or 0))


def stable_seed(text: str, base_seed: int) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{text}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32)


def sanitize_tag(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value).strip("_")
