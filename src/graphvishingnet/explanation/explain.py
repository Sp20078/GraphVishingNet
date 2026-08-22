"""
Explanation Layer for GraphVishingNet

For each flagged (phishing) prediction, surfaces the top-k neighboring
nodes and edges that most contributed to the risk score.

Approach (lightweight, no GNNExplainer needed):
1. Run GNN inference to get per-node logits and embeddings
2. For each flagged node, collect its 1-hop neighbors
3. Score neighbors by:
   - Their own phishing probability (from model predictions)
   - Edge type importance (shared device/IP/URL are strong signals)
   - Embedding similarity (cosine similarity to flagged node)
4. Return top-k explanations as human-readable evidence

Usage:
    python -m src.graphvishingnet.explanation.explain [--model rgcn] [--top-k 5]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

from src.graphvishingnet.model.gnn import create_model
from src.graphvishingnet.model.features import build_hetero_data, split_data
from src.graphvishingnet.graph.build_graph import build_graph


# ---------------------------------------------------------------------------
# Edge type importance weights
# ---------------------------------------------------------------------------

EDGE_IMPORTANCE = {
    "USES_DEVICE": 0.9,   # Shared device is strong signal
    "USES_IP": 0.8,       # Shared IP is strong signal
    "VISITS": 0.85,       # Phishing URL visit is strong signal
    "OWNS": 0.3,          # Subscriber ownership is weak signal
    "SOURCE": 0.5,        # Call initiation is moderate
    "TARGET": 0.5,        # Call reception is moderate
    "REV_OWNS": 0.3,
    "REV_USES_DEVICE": 0.9,
    "REV_USES_IP": 0.8,
    "REV_VISITS": 0.85,
    "REV_SOURCE": 0.5,
    "REV_TARGET": 0.5,
}


# ---------------------------------------------------------------------------
# Explanation Engine
# ---------------------------------------------------------------------------

class ExplanationEngine:
    """
    Generates explanations for GNN predictions.

    For each flagged node, identifies the most influential neighboring
    nodes and edges that contributed to the phishing classification.
    """

    def __init__(self, model, data, G: nx.MultiDiGraph):
        self.model = model
        self.data = data
        self.G = G
        self.device = next(model.parameters()).device

        # Precompute node-to-index mappings
        self.node_to_idx = {}
        self.idx_to_node = {}
        for nt in data.node_types:
            n = data[nt].x.size(0)
            # Build mapping from graph node IDs to PyG indices
            node_ids = [nid for nid in G.nodes() if G.nodes[nid].get("node_type") == nt]
            self.node_to_idx[nt] = {nid: i for i, nid in enumerate(node_ids)}
            self.idx_to_node[nt] = {i: nid for nid, i in self.node_to_idx[nt].items()}

    @torch.no_grad()
    def get_predictions(self) -> dict[str, dict]:
        """
        Run inference and return predictions with probabilities for all nodes.

        Returns dict mapping node_id -> {prediction, probability, embedding_idx}
        """
        self.model.eval()
        logits_dict = self.model(self.data)

        predictions = {}
        for nt in self.data.node_types:
            if nt not in logits_dict:
                continue
            logits = logits_dict[nt]
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            for i in range(len(preds)):
                node_id = self.idx_to_node.get(nt, {}).get(i)
                if node_id is None:
                    continue
                predictions[node_id] = {
                    "node_type": nt,
                    "prediction": preds[i].item(),
                    "phishing_prob": probs[i, 1].item(),
                    "legitimate_prob": probs[i, 0].item(),
                    "pyg_index": i,
                }

        return predictions

    def explain_node(self, node_id: str, predictions: dict,
                     top_k: int = 5) -> dict:
        """
        Generate explanation for a single node.

        Args:
            node_id: Graph node ID (e.g., "phone:PHN-001161")
            predictions: Precomputed predictions dict
            top_k: Number of top contributing neighbors to return

        Returns:
            Explanation dict with evidence nodes and reasoning
        """
        if node_id not in predictions:
            return {"error": f"Node {node_id} not found in predictions"}

        pred = predictions[node_id]
        node_type = pred["node_type"]
        is_phishing = pred["prediction"] == 1
        risk_score = pred["phishing_prob"]

        # Collect 1-hop neighbors with edge info
        neighbors = []
        seen = set()

        # Outgoing edges
        for _, target, edge_data in self.G.out_edges(node_id, data=True):
            edge_type = edge_data.get("edge_type", "UNKNOWN")
            if target not in seen:
                seen.add(target)
                target_pred = predictions.get(target, {})
                neighbors.append({
                    "node_id": target,
                    "node_type": self.G.nodes[target].get("node_type", "Unknown"),
                    "edge_type": edge_type,
                    "direction": "outgoing",
                    "phishing_prob": target_pred.get("phishing_prob", 0.5),
                    "is_phishing_pred": target_pred.get("prediction", 0) == 1,
                })

        # Incoming edges
        for source, _, edge_data in self.G.in_edges(node_id, data=True):
            edge_type = edge_data.get("edge_type", "UNKNOWN")
            if source not in seen:
                seen.add(source)
                source_pred = predictions.get(source, {})
                neighbors.append({
                    "node_id": source,
                    "node_type": self.G.nodes[source].get("node_type", "Unknown"),
                    "edge_type": edge_type,
                    "direction": "incoming",
                    "phishing_prob": source_pred.get("phishing_prob", 0.5),
                    "is_phishing_pred": source_pred.get("prediction", 0) == 1,
                })

        # Score each neighbor's contribution
        for nb in neighbors:
            edge_weight = EDGE_IMPORTANCE.get(nb["edge_type"], 0.5)

            # Score components:
            # 1. Neighbor's own phishing probability
            prob_score = nb["phishing_prob"]

            # 2. Edge type importance
            edge_score = edge_weight

            # 3. Combined contribution score
            nb["contribution_score"] = 0.4 * prob_score + 0.6 * edge_score

            # Generate human-readable reason
            nb["reason"] = self._generate_reason(node_id, nb)

        # Sort by contribution score
        neighbors.sort(key=lambda x: x["contribution_score"], reverse=True)
        top_neighbors = neighbors[:top_k]

        # Build explanation
        explanation = {
            "node_id": node_id,
            "node_type": node_type,
            "prediction": "PHISHING" if is_phishing else "LEGITIMATE",
            "risk_score": round(risk_score, 4),
            "confidence": round(max(pred["phishing_prob"], pred["legitimate_prob"]), 4),
            "total_neighbors": len(neighbors),
            "top_contributing_neighbors": top_neighbors,
            "summary": self._generate_summary(node_id, pred, top_neighbors),
        }

        return explanation

    def _generate_reason(self, source_id: str, neighbor: dict) -> str:
        """Generate human-readable reason for neighbor contribution."""
        edge = neighbor["edge_type"]
        nb_type = neighbor["node_type"]
        nb_id = neighbor["node_id"]
        prob = neighbor["phishing_prob"]

        # Get human-readable edge name
        edge_names = {
            "USES_DEVICE": "shares a device with",
            "USES_IP": "connects from the same IP as",
            "VISITS": "visits the same URL as",
            "OWNS": "owns",
            "SOURCE": "initiated a call to/from",
            "TARGET": "received a call from",
            "REV_OWNS": "is owned by",
            "REV_USES_DEVICE": "device is used by",
            "REV_USES_IP": "IP is used by",
            "REV_VISITS": "URL is visited by",
            "REV_SOURCE": "call source is",
            "REV_TARGET": "call target is",
        }

        edge_name = edge_names.get(edge, f"connected via {edge}")

        # Risk level description
        if prob > 0.8:
            risk = "HIGH risk"
        elif prob > 0.6:
            risk = "elevated risk"
        elif prob > 0.4:
            risk = "moderate risk"
        else:
            risk = "low risk"

        return f"{nb_id} ({nb_type}) {edge_name} this node — {risk} (p={prob:.2f})"

    def _generate_summary(self, node_id: str, pred: dict, top_neighbors: list) -> str:
        """Generate a summary explanation for the prediction."""
        is_phishing = pred["prediction"] == 1
        risk = pred["phishing_prob"]

        if not is_phishing:
            return f"Node {node_id} classified as LEGITIMATE with {pred['legitimate_prob']:.1%} confidence."

        # Count high-risk neighbors
        high_risk = sum(1 for nb in top_neighbors if nb["phishing_prob"] > 0.6)

        # Count shared resource patterns
        shared_devices = sum(1 for nb in top_neighbors if "DEVICE" in nb["edge_type"])
        shared_ips = sum(1 for nb in top_neighbors if "IP" in nb["edge_type"])
        shared_urls = sum(1 for nb in top_neighbors if "VISITS" in nb["edge_type"])

        parts = [f"Node {node_id} flagged as PHISHING (risk={risk:.1%})."]
        if shared_devices:
            parts.append(f"Shares {shared_devices} device(s) with other nodes.")
        if shared_ips:
            parts.append(f"Connected via {shared_ips} shared IP(s).")
        if shared_urls:
            parts.append(f"Visits {shared_urls} shared URL(s).")
        if high_risk:
            parts.append(f"{high_risk} neighboring node(s) also flagged as high-risk.")

        return " ".join(parts)

    def explain_batch(self, predictions: dict, top_k: int = 5,
                      min_risk: float = 0.5, max_explanations: int = 50) -> list[dict]:
        """
        Generate explanations for all flagged (phishing) nodes.

        Args:
            predictions: Precomputed predictions dict
            top_k: Neighbors per explanation
            min_risk: Minimum risk score to explain
            max_explanations: Cap on number of explanations

        Returns:
            List of explanation dicts
        """
        # Filter to phishing predictions above threshold
        flagged = [
            (node_id, pred)
            for node_id, pred in predictions.items()
            if pred["prediction"] == 1 and pred["phishing_prob"] >= min_risk
        ]

        # Sort by risk score descending
        flagged.sort(key=lambda x: x[1]["phishing_prob"], reverse=True)
        flagged = flagged[:max_explanations]

        print(f"[explain] Generating explanations for {len(flagged)} flagged nodes...")

        explanations = []
        for node_id, pred in flagged:
            exp = self.explain_node(node_id, predictions, top_k)
            explanations.append(exp)

        return explanations


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------

def print_explanation(exp: dict, verbose: bool = False):
    """Pretty-print a single explanation."""
    print(f"\n{'─'*60}")
    print(f"  Node: {exp['node_id']} ({exp['node_type']})")
    print(f"  Prediction: {exp['prediction']} (risk={exp['risk_score']:.1%}, confidence={exp['confidence']:.1%})")
    print(f"  Neighbors analyzed: {exp['total_neighbors']}")
    print(f"\n  Summary: {exp['summary']}")
    print(f"\n  Top Contributing Neighbors:")

    for i, nb in enumerate(exp["top_contributing_neighbors"], 1):
        print(f"    {i}. [{nb['contribution_score']:.2f}] {nb['reason']}")

    if verbose:
        print(f"\n  All {exp['total_neighbors']} neighbors:")
        for nb in exp["top_contributing_neighbors"]:
            print(f"    - {nb['node_id']} ({nb['node_type']}) via {nb['edge_type']}: "
                  f"p_phish={nb['phishing_prob']:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate explanations for phishing predictions")
    parser.add_argument("--model", default="rgcn", choices=["rgcn", "graphsage"])
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--model-dir", default="outputs/models")
    parser.add_argument("--top-k", type=int, default=5, help="Top neighbors per explanation")
    parser.add_argument("--min-risk", type=float, default=0.5, help="Min risk score to explain")
    parser.add_argument("--max-explanations", type=int, default=20)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # Build graph
    print("[explain] Building graph...")
    G = build_graph(args.data_dir)

    # Build features
    print("[explain] Building features...")
    data = build_hetero_data(G, args.data_dir)
    data = split_data(data)

    # Load model
    print(f"[explain] Loading {args.model} model...")
    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types if hasattr(data[nt], "x")}
    model = create_model(args.model, data.metadata(), in_channels)

    ckpt_path = Path(args.model_dir) / f"{args.model}_checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    else:
        print(f"  No checkpoint found, using random weights")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    data = data.to(device)

    # Create engine and get predictions
    print("[explain] Running inference...")
    engine = ExplanationEngine(model, data, G)
    predictions = engine.get_predictions()

    n_phishing = sum(1 for p in predictions.values() if p["prediction"] == 1)
    print(f"  Total nodes: {len(predictions)}, Phishing flagged: {n_phishing}")

    # Generate explanations
    print(f"\n{'='*60}")
    print("PHISHING PREDICTION EXPLANATIONS")
    print(f"{'='*60}")

    explanations = engine.explain_batch(
        predictions, args.top_k, args.min_risk, args.max_explanations
    )

    for exp in explanations:
        print_explanation(exp, args.verbose)

    # Summary stats
    print(f"\n{'='*60}")
    print(f"EXPLANATION SUMMARY")
    print(f"{'='*60}")
    print(f"  Total explanations: {len(explanations)}")
    avg_score = np.mean([e["risk_score"] for e in explanations]) if explanations else 0
    print(f"  Average risk score: {avg_score:.1%}")
    avg_neighbors = np.mean([e["total_neighbors"] for e in explanations]) if explanations else 0
    print(f"  Average neighbors: {avg_neighbors:.0f}")
    print(f"{'='*60}")

    # Save explanations
    out_path = Path(args.model_dir) / "explanations.json"
    with open(out_path, "w") as f:
        json.dump(explanations, f, indent=2, default=str)
    print(f"\n[explain] Saved {len(explanations)} explanations to {out_path}")


if __name__ == "__main__":
    main()
