"""
Baseline Models for GraphVishingNet

Trains non-graph baselines (Random Forest, Logistic Regression) on the
same node features used by the GNN. Trains separate models per node type
since each has different feature dimensions.

Uses the same train/val/test splits for fair comparison.
Measures how much graph structure contributes beyond node features alone.

Usage:
    python -m src.graphvishingnet.model.baseline_main [--model random_forest]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from src.graphvishingnet.model.features import build_hetero_data, split_data
from src.graphvishingnet.graph.build_graph import build_graph


# ---------------------------------------------------------------------------
# Feature Extraction
# ---------------------------------------------------------------------------

def extract_flat_features(data, node_type: str, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Extract flat feature arrays for a node type from HeteroData."""
    mask = getattr(data[node_type], f"{split}_mask")
    X = data[node_type].x[mask].cpu().numpy()
    y = data[node_type].y[mask].cpu().numpy()
    return X, y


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
# Baseline Training
# ---------------------------------------------------------------------------

def create_model(model_type: str, seed: int):
    """Create a sklearn model."""
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_type == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train_baseline(
    model_type: str = "random_forest",
    data_dir: str = "data/raw",
    out_dir: str = "outputs/models",
    seed: int = 42,
) -> dict:
    """
    Train baseline models per node type and evaluate.

    Returns dict with metrics.
    """
    print(f"[baseline] Model: {model_type}")

    # Build graph and features
    print("[baseline] Building graph and features...")
    G = build_graph(data_dir)
    data = build_hetero_data(G, data_dir)
    data = split_data(data)

    # Target node types
    target_types = ["Phone", "Device", "IP", "URL", "Subscriber"]

    # Train per-node-type models
    all_results = {}
    all_test_preds = {}
    all_test_trues = {}

    t0_total = time.time()

    for nt in target_types:
        if not hasattr(data[nt], "train_mask"):
            continue

        print(f"\n--- Training baseline for {nt} ---")

        X_train, y_train = extract_flat_features(data, nt, "train")
        X_val, y_val = extract_flat_features(data, nt, "val")
        X_test, y_test = extract_flat_features(data, nt, "test")

        print(f"  Features: {X_train.shape[1]} dims")
        print(f"  Train: {len(X_train)} ({y_train.sum()} phishing)")
        print(f"  Val:   {len(X_val)} ({y_val.sum()} phishing)")
        print(f"  Test:  {len(X_test)} ({y_test.sum()} phishing)")

        # Train
        t0 = time.time()
        model = create_model(model_type, seed)
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        print(f"  Training time: {train_time:.2f}s")

        # Evaluate
        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)

        val_metrics = compute_metrics(y_val, val_pred)
        test_metrics = compute_metrics(y_test, test_pred)

        print(f"  Val  F1: {val_metrics['f1']:.4f}  Acc: {val_metrics['accuracy']:.4f}")
        print(f"  Test F1: {test_metrics['f1']:.4f}  Acc: {test_metrics['accuracy']:.4f}")

        # Feature importance
        feat_imp = None
        if model_type == "random_forest" and hasattr(model, "feature_importances_"):
            feat_imp = model.feature_importances_.tolist()
            top_idx = np.argsort(feat_imp)[::-1][:5]
            print(f"  Top features: {', '.join(f'f{i}={feat_imp[i]:.3f}' for i in top_idx)}")

        all_results[nt] = {
            "train_time": train_time,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "feature_importance": feat_imp,
        }

        all_test_preds[nt] = test_pred
        all_test_trues[nt] = y_test

    total_time = time.time() - t0_total

    # Aggregate test metrics
    y_true_all = np.concatenate(list(all_test_trues.values()))
    y_pred_all = np.concatenate(list(all_test_preds.values()))
    agg_metrics = compute_metrics(y_true_all, y_pred_all)

    print(f"\n{'='*60}")
    print(f"BASELINE RESULTS — {model_type.upper()} (AGGREGATE)")
    print(f"{'='*60}")
    print(f"  Total training time: {total_time:.2f}s")
    print(f"\n  Aggregate Test Metrics:")
    print(f"    Accuracy:  {agg_metrics['accuracy']:.4f}")
    print(f"    Precision: {agg_metrics['precision']:.4f}")
    print(f"    Recall:    {agg_metrics['recall']:.4f}")
    print(f"    F1 Score:  {agg_metrics['f1']:.4f}")
    print(f"\n  Per-Type Test Results:")
    for nt, res in all_results.items():
        m = res["test_metrics"]
        print(f"    {nt:12s}: acc={m['accuracy']:.4f}, f1={m['f1']:.4f}, "
              f"prec={m['precision']:.4f}, recall={m['recall']:.4f}")

    print(f"\n  Confusion Matrix (aggregate test):")
    cm = agg_metrics["confusion_matrix"]
    print(f"    TN={cm[0][0]:>6}  FP={cm[0][1]:>6}")
    print(f"    FN={cm[1][0]:>6}  TP={cm[1][1]:>6}")
    print(f"{'='*60}")

    # Save results
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results = {
        "model_type": model_type,
        "total_time": total_time,
        "aggregate_test": agg_metrics,
        "per_type": all_results,
    }

    results_path = out_path / f"baseline_{model_type}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[baseline] Results saved to {results_path}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train baseline models")
    parser.add_argument("--model", default="random_forest",
                        choices=["random_forest", "logistic_regression"],
                        help="Baseline model type")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out-dir", default="outputs/models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_baseline(
        model_type=args.model,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
