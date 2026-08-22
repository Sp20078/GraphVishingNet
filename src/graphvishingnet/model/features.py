"""
Feature Extraction & PyG Conversion for GraphVishingNet

Reads the graph from CSV data (no Neo4j required), extracts node features
for each entity type, builds edge indices, and converts to PyTorch
Geometric's HeteroData format.

Features extracted per node type:
- Degree-based: in_degree, out_degree, total_degree
- Neighborhood: unique neighbors, shared resource counts
- Entity-specific: model, age, duration stats, etc.
- Campaign: campaign participation flags

Usage:
    python -m src.graphvishingnet.model.features [--data-dir data/raw] [--out-dir data/processed]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

# Import graph builder
from src.graphvishingnet.graph.build_graph import build_graph


# ---------------------------------------------------------------------------
# Feature Extraction
# ---------------------------------------------------------------------------

def extract_phone_features(G: nx.MultiDiGraph, phones_df: pd.DataFrame) -> pd.DataFrame:
    """Extract features for Phone nodes."""
    features = []
    for _, row in phones_df.iterrows():
        node_id = f"phone:{row['phone_id']}"
        if node_id not in G:
            continue

        # Degree features
        in_deg = G.in_degree(node_id)
        out_deg = G.out_degree(node_id)
        total_deg = G.degree(node_id)

        # Neighbor counts by type
        neighbors = defaultdict(int)
        for u, v, data in G.edges(node_id, data=True):
            tgt_type = G.nodes[v].get("node_type", "Unknown")
            neighbors[tgt_type] += 1
        for u, v, data in G.in_edges(node_id, data=True):
            src_type = G.nodes[u].get("node_type", "Unknown")
            neighbors[f"src_{src_type}"] += 1

        # Shared devices count
        shared_devices = 0
        for _, dev, _ in G.out_edges(node_id, data=True):
            if G.nodes[dev].get("node_type") == "Device":
                # Count other phones connected to same device
                other_phones = [
                    n for n, _, _ in G.in_edges(dev, data=True)
                    if G.nodes[n].get("node_type") == "Phone" and n != node_id
                ]
                shared_devices += len(other_phones)

        # Shared IPs count
        shared_ips = 0
        for _, ip, _ in G.out_edges(node_id, data=True):
            if G.nodes[ip].get("node_type") == "IP":
                other_phones = [
                    n for n, _, _ in G.in_edges(ip, data=True)
                    if G.nodes[n].get("node_type") == "Phone" and n != node_id
                ]
                shared_ips += len(other_phones)

        # URL visit count
        url_count = neighbors.get("URL", 0)

        # Call statistics
        call_out = neighbors.get("Call", 0)  # calls initiated
        call_in = neighbors.get("src_Call", 0)  # calls received

        features.append({
            "node_id": node_id,
            "phone_id": row["phone_id"],
            "in_degree": in_deg,
            "out_degree": out_deg,
            "total_degree": total_deg,
            "unique_neighbors": total_deg,
            "shared_device_count": shared_devices,
            "shared_ip_count": shared_ips,
            "url_visit_count": url_count,
            "call_out_count": call_out,
            "call_in_count": call_in,
            "is_phishing": int(row["is_phishing"]),
        })

    return pd.DataFrame(features)


def extract_device_features(G: nx.MultiDiGraph, devices_df: pd.DataFrame) -> pd.DataFrame:
    """Extract features for Device nodes."""
    features = []
    for _, row in devices_df.iterrows():
        node_id = f"device:{row['device_id']}"
        if node_id not in G:
            continue

        # Count phones using this device
        phones_using = 0
        for u, _, _ in G.in_edges(node_id, data=True):
            if G.nodes[u].get("node_type") == "Phone":
                phones_using += 1

        in_deg = G.in_degree(node_id)
        out_deg = G.out_degree(node_id)

        features.append({
            "node_id": node_id,
            "device_id": row["device_id"],
            "in_degree": in_deg,
            "out_degree": out_deg,
            "total_degree": G.degree(node_id),
            "phones_using": phones_using,
            "is_phishing": int(row["is_phishing"]),
        })

    return pd.DataFrame(features)


def extract_ip_features(G: nx.MultiDiGraph, ips_df: pd.DataFrame) -> pd.DataFrame:
    """Extract features for IP nodes."""
    features = []
    for _, row in ips_df.iterrows():
        node_id = f"ip:{row['ip_id']}"
        if node_id not in G:
            continue

        phones_using = sum(
            1 for u, _, _ in G.in_edges(node_id, data=True)
            if G.nodes[u].get("node_type") == "Phone"
        )

        features.append({
            "node_id": node_id,
            "ip_id": row["ip_id"],
            "in_degree": G.in_degree(node_id),
            "out_degree": G.out_degree(node_id),
            "total_degree": G.degree(node_id),
            "phones_using": phones_using,
            "is_vpn": int(row.get("is_vpn", 0)),
            "is_phishing": int(row["is_phishing"]),
        })

    return pd.DataFrame(features)


def extract_url_features(G: nx.MultiDiGraph, urls_df: pd.DataFrame) -> pd.DataFrame:
    """Extract features for URL nodes."""
    features = []
    for _, row in urls_df.iterrows():
        node_id = f"url:{row['url_id']}"
        if node_id not in G:
            continue

        visitor_count = sum(
            1 for u, _, _ in G.in_edges(node_id, data=True)
            if G.nodes[u].get("node_type") == "Phone"
        )

        features.append({
            "node_id": node_id,
            "url_id": row["url_id"],
            "in_degree": G.in_degree(node_id),
            "out_degree": G.out_degree(node_id),
            "total_degree": G.degree(node_id),
            "visitor_count": visitor_count,
            "is_phishing": int(row["is_phishing"]),
        })

    return pd.DataFrame(features)


def extract_call_features(G: nx.MultiDiGraph, calls_df: pd.DataFrame) -> pd.DataFrame:
    """Extract features for Call nodes."""
    features = []
    for _, row in calls_df.iterrows():
        node_id = f"call:{row['call_id']}"
        if node_id not in G:
            continue

        features.append({
            "node_id": node_id,
            "call_id": row["call_id"],
            "in_degree": G.in_degree(node_id),
            "out_degree": G.out_degree(node_id),
            "total_degree": G.degree(node_id),
            "hour": row["hour"],
            "duration_sec": row["duration_sec"],
            "day": row["day"],
            "is_phishing": int(row["is_phishing"]),
        })

    return pd.DataFrame(features)


def extract_subscriber_features(G: nx.MultiDiGraph, subs_df: pd.DataFrame) -> pd.DataFrame:
    """Extract features for Subscriber nodes."""
    features = []
    for _, row in subs_df.iterrows():
        node_id = f"sub:{row['subscriber_id']}"
        if node_id not in G:
            continue

        # Count phones owned
        phones_owned = sum(
            1 for _, v, _ in G.out_edges(node_id, data=True)
            if G.nodes[v].get("node_type") == "Phone"
        )

        # Count phishing phones owned
        phishing_phones = sum(
            1 for _, v, _ in G.out_edges(node_id, data=True)
            if G.nodes[v].get("node_type") == "Phone"
            and G.nodes[v].get("is_phishing", False)
        )

        features.append({
            "node_id": node_id,
            "subscriber_id": row["subscriber_id"],
            "in_degree": G.in_degree(node_id),
            "out_degree": G.out_degree(node_id),
            "total_degree": G.degree(node_id),
            "phones_owned": phones_owned,
            "phishing_phones": phishing_phones,
            "age": row["age"],
            "account_age_months": row["account_age_months"],
            "is_phishing": int(row["is_phishing"]),
        })

    return pd.DataFrame(features)


# ---------------------------------------------------------------------------
# Build PyG HeteroData
# ---------------------------------------------------------------------------

def build_edge_index(G: nx.MultiDiGraph, node_type_a: str, edge_type: str,
                     node_type_b: str, node_to_idx: dict) -> torch.Tensor:
    """
    Build a COO edge index tensor for edges of a given type.

    Returns shape [2, num_edges] tensor.
    """
    edges = []
    for u, v, data in G.edges(data=True):
        if data.get("edge_type") != edge_type:
            continue
        if G.nodes[u].get("node_type") != node_type_a:
            continue
        if G.nodes[v].get("node_type") != node_type_b:
            continue
        src_idx = node_to_idx.get(node_type_a, {}).get(u)
        tgt_idx = node_to_idx.get(node_type_b, {}).get(v)
        if src_idx is not None and tgt_idx is not None:
            edges.append([src_idx, tgt_idx])

    if not edges:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def normalize_features(features: pd.DataFrame, exclude_cols: list[str] = None) -> np.ndarray:
    """Normalize numeric features to [0, 1] range."""
    if exclude_cols is None:
        exclude_cols = []

    numeric_cols = [c for c in features.columns if c not in exclude_cols and features[c].dtype in [np.int64, np.float64, int, float]]
    feat_array = features[numeric_cols].values.astype(np.float32)

    # Min-max normalization per feature
    mins = feat_array.min(axis=0)
    maxs = feat_array.max(axis=0)
    ranges = maxs - mins
    ranges[ranges == 0] = 1  # Avoid division by zero

    normalized = (feat_array - mins) / ranges
    return normalized, numeric_cols


def build_hetero_data(G: nx.MultiDiGraph, data_dir: str = "data/raw") -> HeteroData:
    """
    Build a PyG HeteroData object from the NetworkX graph.

    Steps:
    1. Extract features for each node type
    2. Create node-level tensors
    3. Build edge indices for each edge type
    4. Package into HeteroData
    """
    data_dir = Path(data_dir)
    print(f"[features] Building HeteroData from {data_dir}/")

    # Load DataFrames
    phones_df = pd.read_csv(data_dir / "phones.csv")
    devices_df = pd.read_csv(data_dir / "devices.csv")
    ips_df = pd.read_csv(data_dir / "ips.csv")
    urls_df = pd.read_csv(data_dir / "urls.csv")
    calls_df = pd.read_csv(data_dir / "calls.csv", low_memory=False)
    subs_df = pd.read_csv(data_dir / "subscribers.csv")

    # Extract features
    print("[features] Extracting node features...")
    phone_feats = extract_phone_features(G, phones_df)
    device_feats = extract_device_features(G, devices_df)
    ip_feats = extract_ip_features(G, ips_df)
    url_feats = extract_url_features(G, urls_df)
    call_feats = extract_call_features(G, calls_df)
    sub_feats = extract_subscriber_features(G, subs_df)

    print(f"  Phone features:  {phone_feats.shape}")
    print(f"  Device features: {device_feats.shape}")
    print(f"  IP features:     {ip_feats.shape}")
    print(f"  URL features:    {url_feats.shape}")
    print(f"  Call features:   {call_feats.shape}")
    print(f"  Subscriber features: {sub_feats.shape}")

    # Create node-to-index mappings
    node_types_data = {
        "Phone": phone_feats,
        "Device": device_feats,
        "IP": ip_feats,
        "URL": url_feats,
        "Call": call_feats,
        "Subscriber": sub_feats,
    }

    node_to_idx = {}
    node_counts = {}
    for ntype, feats in node_types_data.items():
        node_to_idx[ntype] = {nid: i for i, nid in enumerate(feats["node_id"])}
        node_counts[ntype] = len(feats)

    # Normalize features and build tensors
    data = HeteroData()
    label_cols = {"is_phishing", "node_id", "phone_id", "device_id", "ip_id", "url_id", "call_id", "subscriber_id"}

    for ntype, feats in node_types_data.items():
        feat_array, col_names = normalize_features(feats, exclude_cols=list(label_cols))
        data[ntype].x = torch.tensor(feat_array, dtype=torch.float32)
        data[ntype].y = torch.tensor(feats["is_phishing"].values, dtype=torch.long)
        print(f"  {ntype}: x shape={data[ntype].x.shape}, y shape={data[ntype].y.shape}")

    # Build edge indices
    print("[features] Building edge indices...")

    # Subscriber -> Phone (OWNS)
    data["Subscriber", "OWNS", "Phone"].edge_index = build_edge_index(
        G, "Subscriber", "OWNS", "Phone", node_to_idx
    )
    print(f"  OWNS: {data['Subscriber', 'OWNS', 'Phone'].edge_index.shape}")

    # Phone -> Device (USES_DEVICE)
    data["Phone", "USES_DEVICE", "Device"].edge_index = build_edge_index(
        G, "Phone", "USES_DEVICE", "Device", node_to_idx
    )
    print(f"  USES_DEVICE: {data['Phone', 'USES_DEVICE', 'Device'].edge_index.shape}")

    # Phone -> IP (USES_IP)
    data["Phone", "USES_IP", "IP"].edge_index = build_edge_index(
        G, "Phone", "USES_IP", "IP", node_to_idx
    )
    print(f"  USES_IP: {data['Phone', 'USES_IP', 'IP'].edge_index.shape}")

    # Phone -> URL (VISITS)
    data["Phone", "VISITS", "URL"].edge_index = build_edge_index(
        G, "Phone", "VISITS", "URL", node_to_idx
    )
    print(f"  VISITS: {data['Phone', 'VISITS', 'URL'].edge_index.shape}")

    # Call -> Phone (SOURCE)
    data["Call", "SOURCE", "Phone"].edge_index = build_edge_index(
        G, "Call", "SOURCE", "Phone", node_to_idx
    )
    print(f"  SOURCE: {data['Call', 'SOURCE', 'Phone'].edge_index.shape}")

    # Call -> Phone (TARGET)
    data["Call", "TARGET", "Phone"].edge_index = build_edge_index(
        G, "Call", "TARGET", "Phone", node_to_idx
    )
    print(f"  TARGET: {data['Call', 'TARGET', 'Phone'].edge_index.shape}")

    # Reverse edges for message passing
    print("[features] Adding reverse edges for message passing...")

    rev_rel_map = {
        ("Subscriber", "OWNS", "Phone"): ("Phone", "REV_OWNS", "Subscriber"),
        ("Phone", "USES_DEVICE", "Device"): ("Device", "REV_USES_DEVICE", "Phone"),
        ("Phone", "USES_IP", "IP"): ("IP", "REV_USES_IP", "Phone"),
        ("Phone", "VISITS", "URL"): ("URL", "REV_VISITS", "Phone"),
        ("Call", "SOURCE", "Phone"): ("Phone", "REV_SOURCE", "Call"),
        ("Call", "TARGET", "Phone"): ("Phone", "REV_TARGET", "Call"),
    }

    for (src, rel, tgt), (rev_src, rev_rel, rev_tgt) in rev_rel_map.items():
        edge_index = data[src, rel, tgt].edge_index
        # Reverse: swap src and tgt, add reverse edge type
        data[rev_src, rev_rel, rev_tgt].edge_index = edge_index.flip(0)

    print(f"  Total edge types: {len(data.edge_types)}")
    print(f"  Total node types: {len(data.node_types)}")

    return data


# ---------------------------------------------------------------------------
# Train/Val/Test Split
# ---------------------------------------------------------------------------

def split_data(data: HeteroData, train_ratio: float = 0.6, val_ratio: float = 0.2,
               seed: int = 42) -> HeteroData:
    """
    Create train/val/test masks for labeled node types.

    For each node type with labels (y), create boolean masks.
    """
    rng = np.random.default_rng(seed)

    for node_type in data.node_types:
        n = data[node_type].x.size(0)
        indices = rng.permutation(n)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)

        train_mask[indices[:n_train]] = True
        val_mask[indices[n_train:n_train + n_val]] = True
        test_mask[indices[n_train + n_val:]] = True

        data[node_type].train_mask = train_mask
        data[node_type].val_mask = val_mask
        data[node_type].test_mask = test_mask

        n_train_phish = data[node_type].y[train_mask].sum().item()
        n_val_phish = data[node_type].y[val_mask].sum().item()
        n_test_phish = data[node_type].y[test_mask].sum().item()
        print(f"  {node_type:12s}: train={train_mask.sum():>6}, val={val_mask.sum():>6}, "
              f"test={test_mask.sum():>6} | phishing: "
              f"train={n_train_phish:.0f}, val={n_val_phish:.0f}, test={n_test_phish:.0f}")

    return data


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract features and build PyG HeteroData")
    parser.add_argument("--data-dir", default="data/raw", help="Input CSV directory")
    parser.add_argument("--out-dir", default="data/processed", help="Output directory")
    args = parser.parse_args()

    # Build graph
    print("[features] Building graph from CSV data...")
    G = build_graph(args.data_dir)

    # Build HeteroData
    data = build_hetero_data(G, args.data_dir)

    # Split
    print("\n[features] Creating train/val/test splits...")
    data = split_data(data)

    # Save
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "hetero_data.pt"
    torch.save(data, out_path)
    print(f"\n[features] Saved HeteroData to {out_path}")

    # Print summary
    print(f"\n{'='*60}")
    print("HETERO DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Node types: {len(data.node_types)}")
    for nt in data.node_types:
        print(f"  {nt:12s}: {data[nt].x.shape[0]:>8} nodes, features={data[nt].x.shape[1]}")
    print(f"Edge types: {len(data.edge_types)}")
    for et in data.edge_types:
        ei = data[et].edge_index
        print(f"  {str(et):40s}: {ei.shape[1]:>10} edges")
    print(f"{'='*60}")

    # Save feature metadata
    meta = {
        "node_types": {nt: {"count": data[nt].x.shape[0], "features": data[nt].x.shape[1]}
                       for nt in data.node_types},
        "edge_types": {str(et): data[et].edge_index.shape[1] for et in data.edge_types},
    }
    meta_path = out / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[features] Metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
