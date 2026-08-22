"""
GNN Training for GraphVishingNet

Trains R-GCN (or GraphSAGE) on the heterogeneous telecom graph for
phishing detection. Includes:
- Weighted cross-entropy loss (handles class imbalance)
- Early stopping on validation F1
- Per-epoch metrics logging
- Model checkpointing

Usage:
    python -m src.graphvishingnet.model.train [--model rgcn] [--epochs 100]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from src.graphvishingnet.model.gnn import create_model
from src.graphvishingnet.model.features import build_hetero_data, split_data
from src.graphvishingnet.graph.build_graph import build_graph


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def compute_class_weights(data, node_types: list[str]) -> dict[str, torch.Tensor]:
    """Compute inverse-frequency class weights for each node type."""
    weights = {}
    for nt in node_types:
        if hasattr(data[nt], "y"):
            y = data[nt].y
            n_pos = y.sum().float()
            n_neg = (1 - y).sum().float()
            total = n_pos + n_neg
            # Weight for phishing class = total / (2 * n_pos)
            w_pos = total / (2 * max(n_pos, 1))
            w_neg = total / (2 * max(n_neg, 1))
            weights[nt] = torch.tensor([w_neg, w_pos])
    return weights


def train_epoch(model, data, optimizer, class_weights, target_types, device):
    """Run one training epoch."""
    model.train()
    optimizer.zero_grad()

    logits_dict = model(data)

    total_loss = 0
    for nt in target_types:
        if nt not in logits_dict:
            continue
        mask = data[nt].train_mask
        if mask.sum() == 0:
            continue

        logits = logits_dict[nt][mask]
        labels = data[nt].y[mask]

        weight = class_weights.get(nt, torch.ones(2)).to(device)
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        total_loss += loss_fn(logits, labels)

    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return total_loss.item()


@torch.no_grad()
def evaluate(model, data, target_types, mask_name: str = "val_mask") -> dict:
    """Evaluate model on a split (val or test)."""
    model.eval()
    all_preds = {}
    all_trues = {}

    for nt in target_types:
        mask = getattr(data[nt], mask_name, None)
        if mask is None or mask.sum() == 0:
            continue
        all_preds[nt] = []
        all_trues[nt] = []

    logits_dict = model(data)

    for nt in target_types:
        mask = getattr(data[nt], mask_name, None)
        if mask is None or mask.sum() == 0:
            continue
        logits = logits_dict[nt][mask]
        labels = data[nt].y[mask]
        preds = logits.argmax(dim=1)

        all_preds[nt].extend(preds.cpu().numpy().tolist())
        all_trues[nt].extend(labels.cpu().numpy().tolist())

    # Aggregate metrics
    y_true = np.concatenate([np.array(v) for v in all_trues.values()]) if all_trues else np.array([])
    y_pred = np.concatenate([np.array(v) for v in all_preds.values()]) if all_preds else np.array([])

    if len(y_true) == 0:
        return {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}

    metrics = compute_metrics(y_true, y_pred)

    # Per-type metrics
    metrics["per_type"] = {}
    for nt in target_types:
        if nt in all_preds and all_preds[nt]:
            metrics["per_type"][nt] = compute_metrics(
                np.array(all_trues[nt]), np.array(all_preds[nt])
            )

    return metrics


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(
    model_type: str = "rgcn",
    data_dir: str = "data/raw",
    out_dir: str = "outputs/models",
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    epochs: int = 100,
    patience: int = 15,
    seed: int = 42,
) -> dict:
    """
    Full training pipeline.

    Returns dict with training history and final metrics.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device: {device}")
    print(f"[train] Model: {model_type}, hidden_dim={hidden_dim}, layers={num_layers}")

    # Build graph and data
    print("[train] Building graph and features...")
    G = build_graph(data_dir)
    data = build_hetero_data(G, data_dir)
    data = split_data(data)
    data = data.to(device)

    # Target node types (those with labels)
    target_types = ["Phone", "Device", "IP", "URL", "Subscriber"]

    # Create model
    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types if hasattr(data[nt], "x")}
    model = create_model(model_type, data.metadata(), in_channels, hidden_dim, num_layers, dropout)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Optimizer and scheduler
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    # Class weights
    class_weights = compute_class_weights(data, target_types)
    print(f"[train] Class weights: {', '.join(f'{k}: {v.tolist()}' for k, v in class_weights.items())}")

    # Training loop
    best_f1 = 0
    best_epoch = 0
    history = []
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"TRAINING — {model_type.upper()}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # Train
        train_loss = train_epoch(model, data, optimizer, class_weights, target_types, device)

        # Evaluate
        val_metrics = evaluate(model, data, target_types, "val_mask")
        train_metrics = evaluate(model, data, target_types, "train_mask")

        # Scheduler step
        scheduler.step(val_metrics["f1"])

        # Log
        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        log = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_f1": train_metrics["f1"],
            "train_acc": train_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_acc": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "lr": lr_now,
            "time": elapsed,
        }
        history.append(log)

        # Print every 5 epochs or on improvement
        if epoch % 5 == 0 or epoch == 1 or val_metrics["f1"] > best_f1:
            print(f"  Epoch {epoch:3d} | loss={train_loss:.4f} | "
                  f"train_f1={train_metrics['f1']:.4f} | "
                  f"val_f1={val_metrics['f1']:.4f} | "
                  f"val_acc={val_metrics['accuracy']:.4f} | "
                  f"lr={lr_now:.2e} | {elapsed:.1f}s")

        # Early stopping + checkpoint
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), out_path / f"{model_type}_best.pt")
            # Save full checkpoint
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "model_type": model_type,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "in_channels": in_channels,
                "metadata": data.metadata(),
            }, out_path / f"{model_type}_checkpoint.pt")

        if epoch - best_epoch >= patience:
            print(f"\n  Early stopping at epoch {epoch} (best F1: {best_f1:.4f} at epoch {best_epoch})")
            break

    print(f"{'='*60}")

    # Load best model and evaluate on test set
    print(f"\n[train] Loading best model from epoch {best_epoch}...")
    model.load_state_dict(torch.load(out_path / f"{model_type}_best.pt", weights_only=True))

    test_metrics = evaluate(model, data, target_types, "test_mask")
    print(f"\n{'='*60}")
    print(f"TEST RESULTS — {model_type.upper()}")
    print(f"{'='*60}")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1']:.4f}")
    print(f"{'='*60}")

    # Per-type results
    if "per_type" in test_metrics:
        print(f"\n  Per-Type Results:")
        for nt, m in test_metrics["per_type"].items():
            print(f"    {nt:12s}: acc={m['accuracy']:.4f}, f1={m['f1']:.4f}, "
                  f"prec={m['precision']:.4f}, recall={m['recall']:.4f}")

    # Save results
    results = {
        "model_type": model_type,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "test_metrics": test_metrics,
        "history": history,
        "config": {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
        },
    }

    results_path = out_path / f"{model_type}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[train] Results saved to {results_path}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train GNN model for phishing detection")
    parser.add_argument("--model", default="rgcn", choices=["rgcn", "graphsage"],
                        help="Model type (default: rgcn)")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out-dir", default="outputs/models")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        model_type=args.model,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
