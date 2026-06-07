"""Executable reconstruction of the official GAT-LSTM-ATT notebook.

The public official notebooks contain placeholders and missing setup variables,
so this module keeps our reproducible data pipeline but replaces the earlier
plain LSTM with the graph-recurrent LSTM cell used in the official code.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv

from .dymgnn_experiment import (
    NODE_FEATURES,
    GraphWindow,
    build_graph_windows,
    build_raw_windows,
    collect_attention,
    metrics_record,
    plot_attention,
    plot_metrics,
    plot_roc,
    predict_windows,
    resolve_validation_window,
    set_global_seed,
)


class OfficialGATLSTMCell(nn.Module):
    """Graph-LSTM cell matching the structure exposed in the official notebook."""

    def __init__(self, in_channels: int, out_channels: int = 20, heads: int = 1, concat: bool = False) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat

        self.conv_i = GATConv(out_channels, out_channels, heads=heads, concat=concat)
        self.conv_f = GATConv(out_channels, out_channels, heads=heads, concat=concat)
        self.conv_c = GATConv(out_channels, out_channels, heads=heads, concat=concat)
        self.conv_o = GATConv(out_channels, out_channels, heads=heads, concat=concat)

        self.W_i = nn.Parameter(torch.empty(in_channels, out_channels))
        self.W_f = nn.Parameter(torch.empty(in_channels, out_channels))
        self.W_c = nn.Parameter(torch.empty(in_channels, out_channels))
        self.W_o = nn.Parameter(torch.empty(in_channels, out_channels))
        self.b_i = nn.Parameter(torch.empty(1, out_channels))
        self.b_f = nn.Parameter(torch.empty(1, out_channels))
        self.b_c = nn.Parameter(torch.empty(1, out_channels))
        self.b_o = nn.Parameter(torch.empty(1, out_channels))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in [self.W_i, self.W_f, self.W_c, self.W_o]:
            nn.init.xavier_uniform_(weight)
        for bias in [self.b_i, self.b_f, self.b_c, self.b_o]:
            nn.init.zeros_(bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        h: torch.Tensor | None = None,
        c: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if h is None:
            h = torch.zeros(x.shape[0], self.out_channels, device=x.device, dtype=x.dtype)
        if c is None:
            c = torch.zeros_like(h)

        i_gate = torch.sigmoid(x @ self.W_i + self.conv_i(h, edge_index) + self.b_i)
        f_gate = torch.sigmoid(x @ self.W_f + self.conv_f(h, edge_index) + self.b_f)
        candidate = torch.tanh(x @ self.W_c + self.conv_c(h, edge_index) + self.b_c)
        c = f_gate * c + i_gate * candidate
        o_gate = torch.sigmoid(x @ self.W_o + self.conv_o(h, edge_index) + self.b_o)
        h = o_gate * torch.tanh(c)
        return h, c


class OfficialStyleGATLSTMAttention(nn.Module):
    """Official-style graph recurrent encoder with global timestamp attention."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 20,
        decoder_hidden: int = 10,
        heads: int = 1,
        periods: int = 6,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.periods = periods
        self.recurrent = OfficialGATLSTMCell(in_channels, hidden_channels, heads=heads, concat=False)
        self.attention_logits = nn.Parameter(torch.zeros(periods))
        self.decoder = nn.Sequential(
            nn.Linear(hidden_channels, decoder_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(decoder_hidden, 1),
        )

    def forward(self, x_seq: torch.Tensor, edge_indices: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h: torch.Tensor | None = None
        c: torch.Tensor | None = None
        states: list[torch.Tensor] = []
        for period in range(self.periods):
            h, c = self.recurrent(x_seq[period], edge_indices[period], h, c)
            states.append(h)

        hidden = torch.stack(states, dim=1)
        weights = torch.softmax(self.attention_logits, dim=0)
        attended = torch.sum(hidden * weights.view(1, -1, 1), dim=1)
        logits = self.decoder(attended).squeeze(-1)
        beta = weights.view(1, -1).expand(x_seq.shape[1], -1)
        return logits, beta


class FocalBCEWithLogitsLoss(nn.Module):
    """Focal BCE for rare-default experiments."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        proba = torch.sigmoid(logits)
        p_t = proba * target + (1.0 - proba) * (1.0 - target)
        loss = bce * torch.pow(1.0 - p_t, self.gamma)
        if self.alpha is not None:
            alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
            loss = loss * alpha_t
        return loss.mean()


class SampleWeightedBCEWithLogitsLoss(nn.Module):
    """BCE with explicit per-class sample weights."""

    def __init__(self, positive_weight: float, negative_weight: float = 1.0) -> None:
        super().__init__()
        self.positive_weight = positive_weight
        self.negative_weight = negative_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        weights = torch.where(
            target.eq(1.0),
            torch.as_tensor(self.positive_weight, dtype=logits.dtype, device=logits.device),
            torch.as_tensor(self.negative_weight, dtype=logits.dtype, device=logits.device),
        )
        return (bce * weights).mean()


def run_official_style_gat_lstm_att_experiment(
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
    hidden_channels: int = 20,
    decoder_hidden: int = 10,
    model_dropout: float = 0.5,
    double_handling: str = "duplicate",
    processed_subdir: str = "processed",
    run_tag: str | None = None,
    area_key: str = "area",
    company_key: str = "provider",
    selection_metric: str = "auc",
    threshold_metric: str = "f1",
    threshold_constraint: bool = False,
    negative_sample_ratio: float | None = None,
    loss_name: str = "bce",
    focal_gamma: float = 2.0,
    focal_alpha: float | None = None,
    class_balance_beta: float = 0.9999,
) -> pd.DataFrame:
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

    output_name = "official_style" if not run_tag else f"official_style_{run_tag}"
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
        print(f"\n=== Training official-style GAT-LSTM-ATT on {layer_type} layer ===")
        windows, graph_summary = build_graph_windows(
            raw_windows=raw_windows,
            layer_type=layer_type,
            dropout_ratio=dropout_ratio,
            max_edges_per_snapshot=max_edges_per_snapshot,
            random_state=random_state,
        )
        graph_records.extend(graph_summary)

        result = train_official_style_layer_model(
            windows=windows,
            layer_type=layer_type,
            epochs=epochs,
            early_stop=early_stop,
            random_state=random_state,
            bootstrap_samples=bootstrap_samples,
            use_pos_weight=use_pos_weight,
            heads=heads,
            hidden_channels=hidden_channels,
            decoder_hidden=decoder_hidden,
            model_dropout=model_dropout,
            double_handling=double_handling,
            selection_metric=selection_metric,
            threshold_metric=threshold_metric,
            threshold_constraint=threshold_constraint,
            negative_sample_ratio=negative_sample_ratio,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            focal_alpha=focal_alpha,
            class_balance_beta=class_balance_beta,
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

    metrics.to_csv(output_dir / "official_style_gat_lstm_att_metrics.csv", index=False)
    probabilities.to_csv(output_dir / "official_style_gat_lstm_att_probabilities.csv", index=False)
    attention.to_csv(output_dir / "official_style_gat_lstm_att_attention.csv", index=False)
    graph_summary_df.to_csv(output_dir / "official_style_gat_lstm_att_graph_summary.csv", index=False)
    (output_dir / "official_style_gat_lstm_att_training_history.json").write_text(
        json.dumps(training_histories, indent=2),
        encoding="utf-8",
    )
    write_official_style_report(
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
        hidden_channels=hidden_channels,
        decoder_hidden=decoder_hidden,
        model_dropout=model_dropout,
        double_handling=double_handling,
        processed_subdir=processed_subdir,
        output_dir=output_dir,
        area_key=area_key,
        company_key=company_key,
        selection_metric=selection_metric,
        threshold_metric=threshold_metric,
        threshold_constraint=threshold_constraint,
        negative_sample_ratio=negative_sample_ratio,
        loss_name=loss_name,
        focal_gamma=focal_gamma,
        focal_alpha=focal_alpha,
        class_balance_beta=class_balance_beta,
    )
    make_official_style_figures(metrics, probabilities, attention, figure_dir)
    return metrics


def train_official_style_layer_model(
    windows: list[GraphWindow],
    layer_type: str,
    epochs: int,
    early_stop: int,
    random_state: int,
    bootstrap_samples: int,
    use_pos_weight: bool,
    heads: int,
    hidden_channels: int,
    decoder_hidden: int,
    model_dropout: float,
    double_handling: str,
    selection_metric: str,
    threshold_metric: str,
    threshold_constraint: bool,
    negative_sample_ratio: float | None,
    loss_name: str,
    focal_gamma: float,
    focal_alpha: float | None,
    class_balance_beta: float,
) -> dict[str, object]:
    train_windows = [window for window in windows if window.split == "train"]
    val_windows = [window for window in windows if window.split == "validation"]
    test_windows = [window for window in windows if window.split == "test"]
    if not train_windows or not val_windows or not test_windows:
        raise ValueError("Need train, validation, and test windows for the official-style experiment.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OfficialStyleGATLSTMAttention(
        in_channels=int(windows[0].x_seq.shape[-1]),
        hidden_channels=hidden_channels,
        decoder_hidden=decoder_hidden,
        heads=heads,
        dropout=model_dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    y_train_for_loss = torch.cat([training_targets_for_window(window, double_handling) for window in train_windows])
    loss_fn, loss_description = build_loss_function(
        y_train=y_train_for_loss,
        device=device,
        use_pos_weight=use_pos_weight,
        loss_name=loss_name,
        focal_gamma=focal_gamma,
        focal_alpha=focal_alpha,
        class_balance_beta=class_balance_beta,
    )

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
            loss_logits, y = loss_inputs_for_official_window(logits, window, double_handling, device)
            loss_logits, y = apply_loss_undersampling(loss_logits, y, negative_sample_ratio)
            loss = loss_fn(loss_logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(y)
            total_nodes += len(y)

        val_predictions = predict_windows(model, val_windows, device, double_handling=double_handling)
        val_loss = probability_bce_loss(val_predictions)
        val_auc = safe_auc_from_predictions(val_predictions)
        val_auprc = safe_auprc_from_predictions(val_predictions)
        val_threshold, val_threshold_score, val_threshold_scores = best_threshold_from_predictions(
            val_predictions,
            metric=threshold_metric,
            constrained=threshold_constraint,
        )
        val_f1 = val_threshold_scores["f1"]
        score = validation_selection_score(
            selection_metric=selection_metric,
            val_auc=val_auc,
            val_auprc=val_auprc,
            val_loss=val_loss,
            threshold_scores=val_threshold_scores,
        )
        row = {
            "epoch": float(epoch),
            "train_loss": total_loss / max(total_nodes, 1),
            "validation_loss": val_loss,
            "validation_auc": float(val_auc) if not np.isnan(val_auc) else np.nan,
            "validation_auprc": float(val_auprc) if not np.isnan(val_auprc) else np.nan,
            "validation_f1": float(val_f1),
            "validation_threshold": float(val_threshold),
            "validation_threshold_score": float(val_threshold_score),
            "validation_precision": float(val_threshold_scores["precision"]),
            "validation_recall": float(val_threshold_scores["recall"]),
            "validation_mcc": float(val_threshold_scores["mcc"]),
            "validation_gmean": float(val_threshold_scores["gmean"]),
            "selection_score": float(score) if not np.isnan(score) else np.nan,
        }
        history.append(row)
        print(
            f"{layer_type} official-style epoch {epoch:03d}: "
            f"train_loss={row['train_loss']:.4f} "
            f"val_auc={row['validation_auc']:.4f} "
            f"val_auprc={row['validation_auprc']:.4f} "
            f"val_f1={row['validation_f1']:.4f} "
            f"score={row['selection_score']:.4f}"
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
    threshold, _, validation_threshold_scores = best_threshold_from_predictions(
        val_predictions,
        metric=threshold_metric,
        constrained=threshold_constraint,
    )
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
    metrics["model"] = "Official-style GAT-LSTM-ATT"
    metrics["heads"] = int(heads)
    metrics["hidden_channels"] = int(hidden_channels)
    metrics["decoder_hidden"] = int(decoder_hidden)
    metrics["model_dropout"] = float(model_dropout)
    metrics["double_handling"] = double_handling
    metrics["selection_metric"] = selection_metric
    metrics["threshold_metric"] = threshold_metric
    metrics["threshold_constraint"] = bool(threshold_constraint)
    metrics["negative_sample_ratio"] = np.nan if negative_sample_ratio is None else float(negative_sample_ratio)
    metrics["loss_name"] = loss_name
    metrics["loss_description"] = loss_description
    metrics["validation_threshold_f1"] = validation_threshold_scores["f1"]
    metrics["validation_threshold_precision"] = validation_threshold_scores["precision"]
    metrics["validation_threshold_recall"] = validation_threshold_scores["recall"]
    metrics["validation_threshold_mcc"] = validation_threshold_scores["mcc"]
    metrics["validation_threshold_gmean"] = validation_threshold_scores["gmean"]
    attention = collect_attention(model, [*val_windows, *test_windows], layer_type, device)
    return {
        "metrics": metrics,
        "probabilities": test_predictions,
        "attention": attention,
        "history": history,
    }


def loss_inputs_for_official_window(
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


def training_targets_for_window(window: GraphWindow, double_handling: str) -> torch.Tensor:
    if len(window.y_loss) == window.original_n * 2:
        if double_handling in {"first", "second", "mean-logit"}:
            return torch.as_tensor(window.y_loan, dtype=torch.float32)
        if double_handling != "duplicate":
            raise ValueError("double_handling must be one of: duplicate, first, second, mean-logit.")
    return window.y_loss.float()


def build_loss_function(
    y_train: torch.Tensor,
    device: torch.device,
    use_pos_weight: bool,
    loss_name: str,
    focal_gamma: float,
    focal_alpha: float | None,
    class_balance_beta: float,
) -> tuple[nn.Module, str]:
    y_train = y_train.float()
    pos = float(torch.sum(y_train == 1).item())
    neg = float(torch.sum(y_train == 0).item())
    if loss_name == "bce" and use_pos_weight:
        loss_name = "pos_weight"

    if loss_name == "bce":
        return nn.BCEWithLogitsLoss(), "BCEWithLogitsLoss"
    if loss_name == "pos_weight":
        pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight), f"BCEWithLogitsLoss(pos_weight={pos_weight.item():.4f})"
    if loss_name == "focal":
        return FocalBCEWithLogitsLoss(gamma=focal_gamma, alpha=focal_alpha), (
            f"FocalBCEWithLogitsLoss(gamma={focal_gamma}, alpha={focal_alpha})"
        )
    if loss_name == "class_balanced":
        pos_weight, neg_weight = effective_number_weights(pos, neg, class_balance_beta)
        return SampleWeightedBCEWithLogitsLoss(pos_weight, neg_weight), (
            f"ClassBalancedBCE(beta={class_balance_beta}, pos_weight={pos_weight:.4f}, neg_weight={neg_weight:.4f})"
        )
    raise ValueError("loss_name must be one of: bce, pos_weight, focal, class_balanced.")


def effective_number_weights(pos: float, neg: float, beta: float) -> tuple[float, float]:
    def weight(count: float) -> float:
        if count <= 0:
            return 0.0
        return (1.0 - beta) / (1.0 - beta**count)

    pos_weight = weight(pos)
    neg_weight = weight(neg)
    total = pos_weight + neg_weight
    if total <= 0:
        return 1.0, 1.0
    return 2.0 * pos_weight / total, 2.0 * neg_weight / total


def apply_loss_undersampling(
    logits: torch.Tensor,
    y: torch.Tensor,
    negative_sample_ratio: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if negative_sample_ratio is None or negative_sample_ratio <= 0:
        return logits, y
    pos_idx = torch.nonzero(y.eq(1), as_tuple=False).flatten()
    neg_idx = torch.nonzero(y.eq(0), as_tuple=False).flatten()
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return logits, y
    keep_neg = min(len(neg_idx), int(np.ceil(float(negative_sample_ratio) * len(pos_idx))))
    if keep_neg >= len(neg_idx):
        return logits, y
    perm = torch.randperm(len(neg_idx), device=logits.device)[:keep_neg]
    keep = torch.cat([pos_idx, neg_idx[perm]])
    return logits[keep], y[keep]


def safe_auc_from_predictions(predictions: pd.DataFrame) -> float:
    from sklearn.metrics import roc_auc_score

    y = predictions["default"].to_numpy(dtype=int)
    proba = predictions["probability"].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, proba))


def safe_auprc_from_predictions(predictions: pd.DataFrame) -> float:
    from sklearn.metrics import average_precision_score

    y = predictions["default"].to_numpy(dtype=int)
    proba = predictions["probability"].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, proba))


def best_f1_threshold_from_predictions(predictions: pd.DataFrame) -> tuple[float, float]:
    threshold, _, scores = best_threshold_from_predictions(predictions, metric="f1", constrained=False)
    return threshold, scores["f1"]


def best_threshold_from_predictions(
    predictions: pd.DataFrame,
    metric: str = "f1",
    constrained: bool = False,
) -> tuple[float, float, dict[str, float]]:
    from sklearn.metrics import roc_curve

    y = predictions["default"].to_numpy(dtype=int)
    proba = predictions["probability"].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        empty = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "mcc": 0.0, "gmean": 0.0}
        return 0.5, 0.0, empty
    if metric == "fixed_0_5":
        return threshold_score_at(y, proba, 0.5, metric="f1")
    if metric == "prior":
        return threshold_score_at(y, proba, float(np.mean(y)), metric="f1")

    fpr, tpr, thresholds = roc_curve(y, proba)
    finite = np.isfinite(thresholds)
    fpr = fpr[finite]
    tpr = tpr[finite]
    thresholds = thresholds[finite]
    positives = float(np.sum(y == 1))
    negatives = float(np.sum(y == 0))
    tp = tpr * positives
    fp = fpr * negatives
    fn = positives - tp
    tn = negatives - fp
    tnr = 1.0 - fpr
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = tpr
    f1 = np.divide(2.0 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    gmean = np.sqrt(np.clip(tpr * tnr, 0.0, None))
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, mcc_den, out=np.zeros_like(tp), where=mcc_den > 0)

    metric_values = {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "mcc": mcc,
        "gmean": gmean,
    }
    if metric not in metric_values:
        raise ValueError("threshold_metric must be one of: f1, precision, recall, mcc, gmean, prior, fixed_0_5.")

    mask = np.ones_like(thresholds, dtype=bool)
    if constrained:
        mask &= tpr >= tnr
    if not np.any(mask):
        mask = np.ones_like(thresholds, dtype=bool)
    candidate_scores = np.where(mask, metric_values[metric], -np.inf)
    idx = int(np.nanargmax(candidate_scores))
    threshold = float(thresholds[idx])
    scores = {
        "f1": float(f1[idx]),
        "precision": float(precision[idx]),
        "recall": float(recall[idx]),
        "mcc": float(mcc[idx]),
        "gmean": float(gmean[idx]),
    }
    return threshold, float(metric_values[metric][idx]), scores


def threshold_score_at(y: np.ndarray, proba: np.ndarray, threshold: float, metric: str) -> tuple[float, float, dict[str, float]]:
    pred = proba >= threshold
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    tn = float(np.sum((pred == 0) & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    tpr = recall
    tnr = tn / (tn + fp) if tn + fp else 0.0
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    scores = {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "mcc": ((tp * tn - fp * fn) / denom) if denom else 0.0,
        "gmean": float(np.sqrt(max(tpr * tnr, 0.0))),
    }
    return float(threshold), scores.get(metric, f1), scores


def validation_selection_score(
    selection_metric: str,
    val_auc: float,
    val_auprc: float,
    val_loss: float,
    threshold_scores: dict[str, float],
) -> float:
    if selection_metric == "auc":
        return val_auc if not np.isnan(val_auc) else -val_loss
    if selection_metric == "auprc":
        return val_auprc if not np.isnan(val_auprc) else -val_loss
    if selection_metric in threshold_scores:
        return threshold_scores[selection_metric]
    if selection_metric == "loss":
        return -val_loss
    raise ValueError("selection_metric must be one of: auc, auprc, f1, precision, recall, mcc, gmean, loss.")


def probability_bce_loss(predictions: pd.DataFrame) -> float:
    y = predictions["default"].to_numpy(dtype=float)
    proba = predictions["probability"].to_numpy(dtype=float)
    proba = np.clip(proba, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(proba) + (1.0 - y) * np.log(1.0 - proba)))


def make_official_style_figures(metrics: pd.DataFrame, probabilities: pd.DataFrame, attention: pd.DataFrame, figure_dir: Path) -> None:
    if metrics.empty:
        return
    plot_metrics(metrics, figure_dir / "official_style_gat_lstm_att_metrics_vs_paper.png")
    if not attention.empty:
        plot_attention(attention, figure_dir / "official_style_gat_lstm_att_attention.png")
    if not probabilities.empty:
        plot_roc(probabilities, figure_dir / "official_style_gat_lstm_att_roc.png")


def write_official_style_report(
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
    hidden_channels: int,
    decoder_hidden: int,
    model_dropout: float,
    double_handling: str,
    processed_subdir: str,
    output_dir: Path,
    area_key: str,
    company_key: str,
    selection_metric: str,
    threshold_metric: str,
    threshold_constraint: bool,
    negative_sample_ratio: float | None,
    loss_name: str,
    focal_gamma: float,
    focal_alpha: float | None,
    class_balance_beta: float,
) -> None:
    report = {
        "experiment": "Official-style executable reconstruction of GAT-LSTM-ATT",
        "official_code_attempt": {
            "official_repo": "https://github.com/Banking-Analytics-Lab/GAT-LSTM-ATT.git",
            "official_commit_inspected": "afe696eeaa4948142153bd522febeb47fc1c995c",
            "direct_run_status": "blocked: public notebooks contain missing variables and placeholder hyperparameters",
        },
        "paper_alignment": {
            "graph_recurrent_cell": "GATConv is inside each LSTM gate, following the official notebook structure",
            "attention": "global learned six-timestamp softmax weights, matching the official notebook's scalar probs[period] usage",
            "decoder": f"Dense {hidden_channels}->{decoder_hidden}, ReLU, Dropout {model_dropout}, Dense {decoder_hidden}->1",
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "epochs_requested": epochs,
            "early_stop": early_stop,
            "heads": heads,
            "hidden_channels": hidden_channels,
            "decoder_hidden": decoder_hidden,
            "model_dropout": model_dropout,
            "double_handling": double_handling,
            "selection_metric": selection_metric,
            "threshold_metric": threshold_metric,
            "threshold_constraint": threshold_constraint,
            "loss_name": loss_name,
            "negative_sample_ratio": negative_sample_ratio,
            "area_key": area_key,
            "company_key": company_key,
        },
        "local_adaptations": [
            "Uses the local reproducible raw-ZIP data pipeline because the public official notebooks omit setup variables and intermediate files.",
            "H and C are initialized to zero; the public code explicitly mentions C and the paper permits zero initialization.",
            "The public official code computes an output gate but does not assign H = O * tanh(C); this reconstruction uses the paper's LSTM equation.",
            "The paper reports a validation dataset but the public code does not expose the split; this run holds out the last training window for validation.",
            "The current run uses the processed local sample, not the full paper-scale graph.",
        ],
        "capacity_controls": {
            "layer_types": layer_types,
            "graph_dropout": dropout_ratio,
            "max_edges_per_snapshot": max_edges_per_snapshot,
            "use_pos_weight": use_pos_weight,
            "focal_gamma": focal_gamma,
            "focal_alpha": focal_alpha,
            "class_balance_beta": class_balance_beta,
        },
        "preprocessing": scaler_report,
        "processed_subdir": processed_subdir,
        "metrics": metrics.to_dict("records"),
    }
    out = output_dir / "official_style_gat_lstm_att_experiment_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
