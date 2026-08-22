"""
Unified Evaluation for GraphVishingNet

Loads results from all trained models (GNN, RF, LR), generates:
- Side-by-side comparison table
- Per-node-type breakdown
- Confusion matrices
- Inference time benchmarks
- Saves a complete comparison report

Usage:
    python -m src.graphvishingnet.evaluation.evaluate
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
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
# Load existing results
# ---------------------------------------------------------------------------

def load_results(model_dir: str = "outputs/models") -> dict:
    """Load all model results from JSON files."""
    model_dir = Path(model_dir)
    results = {}

    for f in model_dir.glob("*_results.json"):
        with open(f) as fh:
            data = json.load(fh)
        name = f.stem.replace("_results", "")
        results[name] = data

    return results


# ---------------------------------------------------------------------------
# GNN inference timing
# ---------------------------------------------------------------------------

def benchmark_gnn_inference(model_type: str, data_dir: str = "data/raw",
                            checkpoint_dir: str = "outputs/models",
                            n_runs: int = 10) -> dict:
    """Benchmark GNN inference time."""
    print(f"  [bench] Loading graph and data for {model_type}...")
    G = build_graph(data_dir)
    data = build_hetero_data(G, data_dir)
    data = split_data(data)

    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types if hasattr(data[nt], "x")}
    model = create_model(model_type, data.metadata(), in_channels)

    ckpt_path = Path(checkpoint_dir) / f"{model_type}_checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  [bench] Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    else:
        print(f"  [bench] No checkpoint found, using random weights")

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    data = data.to(device)

    # Warmup
    with torch.no_grad():
        _ = model(data)

    # Time inference
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(data)
        times.append(time.perf_counter() - t0)

    avg_time = np.mean(times)
    std_time = np.std(times)
    p50 = np.percentile(times, 50)
    p95 = np.percentile(times, 95)

    # Count nodes for rate
    target_types = ["Phone", "Device", "IP", "URL", "Subscriber"]
    total_nodes = sum(data[nt].x.size(0) for nt in target_types)
    rate = total_nodes / avg_time

    return {
        "avg_ms": avg_time * 1000,
        "std_ms": std_time * 1000,
        "p50_ms": p50 * 1000,
        "p95_ms": p95 * 1000,
        "n_runs": n_runs,
        "total_nodes": total_nodes,
        "nodes_per_sec": rate,
    }


# ---------------------------------------------------------------------------
# Baseline inference timing
# ---------------------------------------------------------------------------

def benchmark_baseline_inference(model_type: str, sklearn_model_type: str,
                                 data_dir: str = "data/raw",
                                 n_runs: int = 10) -> dict:
    """Benchmark sklearn baseline inference time (per-type models)."""
    from src.graphvishingnet.model.baseline import create_model, extract_flat_features

    G = build_graph(data_dir)
    data = build_hetero_data(G, data_dir)
    data = split_data(data)

    target_types = ["Phone", "Device", "IP", "URL", "Subscriber"]
    models = {}
    total_test = 0

    # Train per-type models and collect test data
    for nt in target_types:
        X_tr, y_tr = extract_flat_features(data, nt, "train")
        X_te, _ = extract_flat_features(data, nt, "test")
        m = create_model(sklearn_model_type, seed=42)
        m.fit(X_tr, y_tr)
        models[nt] = (m, X_te)
        total_test += len(X_te)

    # Warmup
    for nt, (m, X_te) in models.items():
        _ = m.predict(X_te[:5])

    # Time inference across all types
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for nt, (m, X_te) in models.items():
            _ = m.predict(X_te)
        times.append(time.perf_counter() - t0)

    avg_time = np.mean(times)
    rate = total_test / avg_time

    return {
        "avg_ms": avg_time * 1000,
        "std_ms": np.std(times) * 1000,
        "p50_ms": np.percentile(times, 50) * 1000,
        "p95_ms": np.percentile(times, 95) * 1000,
        "n_runs": n_runs,
        "total_nodes": total_test,
        "nodes_per_sec": rate,
    }


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------

def generate_report(model_dir: str = "outputs/models", data_dir: str = "data/raw") -> dict:
    """Generate the full comparison report."""
    print("="*70)
    print("GRAPHVISHINGNET — MODEL COMPARISON REPORT")
    print("="*70)

    # Load results
    print("\n[1] Loading model results...")
    results = load_results(model_dir)

    if not results:
        print("  No results found! Train models first.")
        return {}

    # ---- Comparison Table ----
    print(f"\n{'='*70}")
    print("[2] AGGREGATE TEST METRICS")
    print(f"{'='*70}")

    header = f"{'Model':<25s} {'Accuracy':>10s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}"
    print(header)
    print("-" * len(header))

    comparison = {}
    for name, res in sorted(results.items()):
        # Handle different result formats
        if "test_metrics" in res:
            m = res["test_metrics"]
        elif "aggregate_test" in res:
            m = res["aggregate_test"]
        else:
            continue

        row = f"{name:<25s} {m['accuracy']:>10.4f} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f}"
        print(row)
        comparison[name] = m

    # ---- Per-Type Breakdown ----
    print(f"\n{'='*70}")
    print("[3] PER-NODE-TYPE F1 SCORES")
    print(f"{'='*70}")

    types = ["Phone", "Device", "IP", "URL", "Subscriber"]
    type_header = f"{'Model':<25s}" + "".join(f" {t:>12s}" for t in types)
    print(type_header)
    print("-" * len(type_header))

    for name, res in sorted(results.items()):
        if "per_type" in res:
            # Baseline format
            row = f"{name:<25s}"
            for t in types:
                if t in res["per_type"]:
                    f1 = res["per_type"][t]["test_metrics"]["f1"]
                    row += f" {f1:>12.4f}"
                else:
                    row += f" {'N/A':>12s}"
            print(row)
        elif "test_metrics" in res and "per_type" in res.get("test_metrics", {}):
            # GNN format
            row = f"{name:<25s}"
            for t in types:
                pt = res["test_metrics"]["per_type"]
                if t in pt:
                    row += f" {pt[t]['f1']:>12.4f}"
                else:
                    row += f" {'N/A':>12s}"
            print(row)

    # ---- Confusion Matrices ----
    print(f"\n{'='*70}")
    print("[4] CONFUSION MATRICES (aggregate test)")
    print(f"{'='*70}")

    for name, res in sorted(results.items()):
        cm = None
        if "test_metrics" in res and "confusion_matrix" in res["test_metrics"]:
            cm = res["test_metrics"]["confusion_matrix"]
        elif "aggregate_test" in res and "confusion_matrix" in res["aggregate_test"]:
            cm = res["aggregate_test"]["confusion_matrix"]

        if cm:
            print(f"\n  {name}:")
            print(f"    TN={cm[0][0]:>6}  FP={cm[0][1]:>6}")
            print(f"    FN={cm[1][0]:>6}  TP={cm[1][1]:>6}")

    # ---- Inference Benchmarks ----
    print(f"\n{'='*70}")
    print("[5] INFERENCE TIME BENCHMARKS")
    print(f"{'='*70}")

    benchmarks = {}

    # GNN benchmarks
    for model_type in ["rgcn", "graphsage"]:
        ckpt = Path(model_dir) / f"{model_type}_checkpoint.pt"
        if ckpt.exists():
            print(f"\n  Benchmarking {model_type}...")
            try:
                bench = benchmark_gnn_inference(model_type, data_dir, model_dir)
                benchmarks[model_type] = bench
                print(f"    Avg: {bench['avg_ms']:.1f}ms | P50: {bench['p50_ms']:.1f}ms | "
                      f"P95: {bench['p95_ms']:.1f}ms | {bench['nodes_per_sec']:.0f} nodes/s")
            except Exception as e:
                print(f"    Error: {e}")

    # Baseline benchmarks
    for name, sklearn_type in [("baseline_random_forest", "random_forest"),
                                ("baseline_logistic_regression", "logistic_regression")]:
        if name in results:
            print(f"\n  Benchmarking {name}...")
            try:
                bench = benchmark_baseline_inference(name, sklearn_type, data_dir)
                benchmarks[name] = bench
                print(f"    Avg: {bench['avg_ms']:.1f}ms | P50: {bench['p50_ms']:.1f}ms | "
                      f"P95: {bench['p95_ms']:.1f}ms | {bench['nodes_per_sec']:.0f} nodes/s")
            except Exception as e:
                print(f"    Error: {e}")

    # Benchmark summary table
    if benchmarks:
        print(f"\n  {'Model':<30s} {'Avg (ms)':>10s} {'P95 (ms)':>10s} {'Nodes/s':>12s}")
        print("  " + "-" * 62)
        for name, b in sorted(benchmarks.items()):
            print(f"  {name:<30s} {b['avg_ms']:>10.1f} {b['p95_ms']:>10.1f} {b['nodes_per_sec']:>12.0f}")

    # ---- Near-Real-Time Assessment ----
    print(f"\n{'='*70}")
    print("[6] NEAR-REAL-TIME ASSESSMENT")
    print(f"{'='*70}")

    if benchmarks:
        fastest_gnn = min(
            (b for k, b in benchmarks.items() if k in ["rgcn", "graphsage"]),
            key=lambda x: x["avg_ms"],
            default=None,
        )
        if fastest_gnn:
            rate = fastest_gnn["nodes_per_sec"]
            print(f"  GNN inference: {fastest_gnn['avg_ms']:.1f}ms for {fastest_gnn['total_nodes']} nodes")
            print(f"  Throughput: {rate:.0f} nodes/second")
            if fastest_gnn["avg_ms"] < 100:
                print(f"  ✓ Meets near-real-time threshold (<100ms)")
            else:
                print(f"  ✗ Above near-real-time threshold (100ms)")
    else:
        print("  No benchmarks available.")

    # ---- Summary ----
    print(f"\n{'='*70}")
    print("[7] SUMMARY & RECOMMENDATIONS")
    print(f"{'='*70}")

    best_model = max(comparison.items(), key=lambda x: x[1]["f1"])
    print(f"  Best model by F1: {best_model[0]} ({best_model[1]['f1']:.4f})")

    # Graph contribution analysis
    if "rgcn" in comparison and "baseline_random_forest" in comparison:
        gnn_f1 = comparison["rgcn"]["f1"]
        rf_f1 = comparison["baseline_random_forest"]["f1"]
        delta = gnn_f1 - rf_f1
        print(f"\n  Graph contribution (GNN vs RF): ΔF1 = {delta:+.4f}")
        if delta > 0.05:
            print("  ✓ Graph structure provides significant improvement")
        elif delta > 0:
            print("  ~ Graph structure provides modest improvement")
        else:
            print("  ✗ Baseline performs comparably (graph features already capture signal)")

    print(f"\n{'='*70}")

    # Save full report
    report = {
        "comparison": comparison,
        "per_type": {},
        "benchmarks": benchmarks,
    }

    # Collect per-type for report
    for name, res in results.items():
        if "per_type" in res:
            report["per_type"][name] = {
                nt: res["per_type"][nt]["test_metrics"]["f1"]
                for nt in types if nt in res["per_type"]
            }
        elif "test_metrics" in res and "per_type" in res.get("test_metrics", {}):
            report["per_type"][name] = {
                nt: res["test_metrics"]["per_type"][nt]["f1"]
                for nt in types if nt in res["test_metrics"]["per_type"]
            }

    out_path = Path(model_dir) / "comparison_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[evaluate] Full report saved to {out_path}")

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate and compare all models")
    parser.add_argument("--model-dir", default="outputs/models")
    parser.add_argument("--data-dir", default="data/raw")
    args = parser.parse_args()
    generate_report(args.model_dir, args.data_dir)


if __name__ == "__main__":
    main()
