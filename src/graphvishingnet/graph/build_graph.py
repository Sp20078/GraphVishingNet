"""
Graph Construction — Build a NetworkX heterogeneous graph from synthetic CSV data.

Loads the generated data and constructs a directed multigraph with typed nodes
and edges. Produces statistics and runs sanity-check queries.

Usage:
    python -m src.graphvishingnet.graph.build_graph [--data-dir data/raw]
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_graph(data_dir: str = "data/raw") -> nx.MultiDiGraph:
    """
    Build a directed multigraph from the synthetic CSV data.

    Node types: Phone, Subscriber, Device, IP, URL, Call
    Edge types: OWNS, USES_DEVICE, USES_IP, VISITS, SOURCE, TARGET
    """
    data_dir = Path(data_dir)
    print(f"[build_graph] Loading data from {data_dir}/")

    # Load all CSVs
    subscribers = pd.read_csv(data_dir / "subscribers.csv")
    phones = pd.read_csv(data_dir / "phones.csv")
    devices = pd.read_csv(data_dir / "devices.csv")
    ips = pd.read_csv(data_dir / "ips.csv")
    urls = pd.read_csv(data_dir / "urls.csv")
    calls = pd.read_csv(data_dir / "calls.csv")
    phone_device = pd.read_csv(data_dir / "phone_device_links.csv")
    phone_ip = pd.read_csv(data_dir / "phone_ip_links.csv")
    phone_url = pd.read_csv(data_dir / "phone_url_links.csv")

    G = nx.MultiDiGraph()

    # ---- Add nodes ----
    print("[build_graph] Adding nodes...")

    for _, row in subscribers.iterrows():
        G.add_node(
            f"sub:{row['subscriber_id']}",
            node_type="Subscriber",
            subscriber_id=row["subscriber_id"],
            name=row["name"],
            age=int(row["age"]),
            account_age_months=int(row["account_age_months"]),
            is_phishing=bool(row["is_phishing"]),
        )

    for _, row in phones.iterrows():
        G.add_node(
            f"phone:{row['phone_id']}",
            node_type="Phone",
            phone_id=row["phone_id"],
            msisdn=row["msisdn"],
            subscriber_id=row["subscriber_id"],
            is_phishing=bool(row["is_phishing"]),
        )

    for _, row in devices.iterrows():
        G.add_node(
            f"device:{row['device_id']}",
            node_type="Device",
            device_id=row["device_id"],
            imei=row["imei"],
            model=row["model"],
            is_phishing=bool(row["is_phishing"]),
        )

    for _, row in ips.iterrows():
        G.add_node(
            f"ip:{row['ip_id']}",
            node_type="IP",
            ip_id=row["ip_id"],
            address=row["address"],
            is_vpn=bool(row["is_vpn"]),
            is_phishing=bool(row["is_phishing"]),
        )

    for _, row in urls.iterrows():
        G.add_node(
            f"url:{row['url_id']}",
            node_type="URL",
            url_id=row["url_id"],
            url=row["url"],
            domain=row["domain"],
            is_phishing=bool(row["is_phishing"]),
        )

    for _, row in calls.iterrows():
        G.add_node(
            f"call:{row['call_id']}",
            node_type="Call",
            call_id=row["call_id"],
            day=int(row["day"]),
            hour=int(row["hour"]),
            duration_sec=int(row["duration_sec"]),
            is_phishing=bool(row["is_phishing"]),
            campaign_id=row["campaign_id"] if pd.notna(row["campaign_id"]) else None,
        )

    # ---- Add edges ----
    print("[build_graph] Adding edges...")

    # Subscriber → Phone (OWNS)
    for _, row in phones.iterrows():
        G.add_edge(
            f"sub:{row['subscriber_id']}",
            f"phone:{row['phone_id']}",
            edge_type="OWNS",
        )

    # Phone → Device (USES_DEVICE)
    for _, row in phone_device.iterrows():
        G.add_edge(
            f"phone:{row['phone_id']}",
            f"device:{row['device_id']}",
            edge_type="USES_DEVICE",
        )

    # Phone → IP (USES_IP)
    for _, row in phone_ip.iterrows():
        G.add_edge(
            f"phone:{row['phone_id']}",
            f"ip:{row['ip_id']}",
            edge_type="USES_IP",
        )

    # Phone → URL (VISITS)
    for _, row in phone_url.iterrows():
        G.add_edge(
            f"phone:{row['phone_id']}",
            f"url:{row['url_id']}",
            edge_type="VISITS",
        )

    # Call → source Phone (SOURCE), Call → target Phone (TARGET)
    for _, row in calls.iterrows():
        call_id = f"call:{row['call_id']}"
        G.add_edge(call_id, f"phone:{row['source_phone']}", edge_type="SOURCE")
        G.add_edge(call_id, f"phone:{row['target_phone']}", edge_type="TARGET")

    print(f"[build_graph] Graph built successfully")
    return G


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def print_statistics(G: nx.MultiDiGraph) -> dict:
    """Print comprehensive graph statistics and return them as a dict."""
    stats = {}

    # Node counts by type
    node_types = Counter(nx.get_node_attributes(G, "node_type").values())
    stats["node_counts"] = dict(node_types)
    total_nodes = sum(node_types.values())

    # Edge counts by type
    edge_types = Counter(nx.get_edge_attributes(G, "edge_type").values())
    stats["edge_counts"] = dict(edge_types)
    total_edges = sum(edge_types.values())

    print(f"\n{'='*60}")
    print("GRAPH STATISTICS")
    print(f"{'='*60}")
    print(f"Total nodes: {total_nodes:,}")
    print(f"Total edges: {total_edges:,}")
    print(f"Node types:  {len(node_types)}")
    print(f"Edge types:  {len(edge_types)}")

    print(f"\n--- Node Counts ---")
    for ntype, count in sorted(node_types.items()):
        print(f"  {ntype:15s} {count:>8,}")

    print(f"\n--- Edge Counts ---")
    for etype, count in sorted(edge_types.items()):
        print(f"  {etype:15s} {count:>8,}")

    # Degree statistics
    degrees = [d for _, d in G.degree()]
    stats["avg_degree"] = np.mean(degrees)
    stats["max_degree"] = max(degrees)
    stats["median_degree"] = np.median(degrees)

    print(f"\n--- Degree Statistics ---")
    print(f"  Average degree:  {stats['avg_degree']:.2f}")
    print(f"  Median degree:   {stats['median_degree']:.0f}")
    print(f"  Max degree:      {stats['max_degree']:,}")

    # Phishing vs legitimate nodes
    phishing_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("is_phishing", False))
    stats["phishing_nodes"] = phishing_nodes
    stats["phishing_ratio"] = phishing_nodes / total_nodes if total_nodes > 0 else 0

    print(f"\n--- Phishing Signal ---")
    print(f"  Phishing nodes:  {phishing_nodes:,} / {total_nodes:,} ({stats['phishing_ratio']:.2%})")

    # Connectivity (largest weakly connected component)
    largest_wcc = max(nx.weakly_connected_components(G), key=len)
    stats["largest_wcc_size"] = len(largest_wcc)
    stats["num_weakly_connected_components"] = nx.number_weakly_connected_components(G)

    print(f"\n--- Connectivity ---")
    print(f"  Weakly connected components: {stats['num_weakly_connected_components']:,}")
    print(f"  Largest WCC size:            {stats['largest_wcc_size']:,} "
          f"({stats['largest_wcc_size']/total_nodes:.1%} of nodes)")

    print(f"{'='*60}\n")
    return stats


# ---------------------------------------------------------------------------
# Sanity-Check Queries
# ---------------------------------------------------------------------------

def sanity_checks(G: nx.MultiDiGraph):
    """Run graph-based sanity checks to verify campaign structure."""
    print(f"\n{'='*60}")
    print("SANITY CHECKS — Phishing Campaign Detection")
    print(f"{'='*60}")

    # 1. Find phones sharing devices
    device_phones = defaultdict(set)
    for u, v, data in G.edges(data=True):
        if data.get("edge_type") == "USES_DEVICE" and G.nodes[u].get("node_type") == "Phone":
            device_phones[v].add(u)

    shared_device_groups = {
        dev: phones for dev, phones in device_phones.items() if len(phones) > 1
    }
    phishing_shared = {
        dev: phones for dev, phones in shared_device_groups.items()
        if G.nodes[dev].get("is_phishing", False)
    }
    print(f"\n1. Devices shared by multiple phones: {len(shared_device_groups):,}")
    print(f"   Phishing devices shared:           {len(phishing_shared):,}")

    if phishing_shared:
        top_dev = max(phishing_shared, key=lambda d: len(phishing_shared[d]))
        print(f"   Example: {top_dev} shared by {len(phishing_shared[top_dev])} phones")
        print(f"     Phones: {list(phishing_shared[top_dev])[:5]}")

    # 2. Find phones sharing IPs
    ip_phones = defaultdict(set)
    for u, v, data in G.edges(data=True):
        if data.get("edge_type") == "USES_IP" and G.nodes[u].get("node_type") == "Phone":
            ip_phones[v].add(u)

    shared_ip_groups = {ip: phones for ip, phones in ip_phones.items() if len(phones) > 1}
    phishing_ip = {
        ip: phones for ip, phones in shared_ip_groups.items()
        if G.nodes[ip].get("is_phishing", False)
    }
    print(f"\n2. IPs shared by multiple phones: {len(shared_ip_groups):,}")
    print(f"   Phishing IPs shared:           {len(phishing_ip):,}")

    # 3. Find URLs visited by multiple phones
    url_visitors = defaultdict(set)
    for u, v, data in G.edges(data=True):
        if data.get("edge_type") == "VISITS" and G.nodes[u].get("node_type") == "Phone":
            url_visitors[v].add(u)

    popular_urls = {url: visitors for url, visitors in url_visitors.items() if len(visitors) > 3}
    phishing_urls = {
        url: visitors for url, visitors in popular_urls.items()
        if G.nodes[url].get("is_phishing", False)
    }
    print(f"\n3. URLs visited by >3 phones: {len(popular_urls):,}")
    print(f"   Phishing URLs:              {len(phishing_urls):,}")

    if phishing_urls:
        top_url = max(phishing_urls, key=lambda u: len(phishing_urls[u]))
        print(f"   Example: {top_url} visited by {len(phishing_urls[top_url])} phones")

    # 4. Campaign call density (calls between known phishing phones)
    phishing_phones = {
        n for n, d in G.nodes(data=True)
        if d.get("node_type") == "Phone" and d.get("is_phishing", False)
    }
    campaign_calls = 0
    cross_calls = 0
    for u, v, data in G.edges(data=True):
        if data.get("edge_type") != "SOURCE":
            continue
        call_node = G.nodes[u]
        if not call_node.get("is_phishing", False):
            continue
        campaign_calls += 1
        # Check if target is also phishing
        for _, t, _ in G.edges(u, data=True):
            if t in phishing_phones:
                cross_calls += 1
                break

    print(f"\n4. Phishing calls:              {campaign_calls:,}")
    print(f"   Between phishing phones:     {cross_calls:,}")

    # 5. High-degree phishing nodes
    phone_degrees = [
        (n, G.degree(n))
        for n, d in G.nodes(data=True)
        if d.get("node_type") == "Phone"
    ]
    phone_degrees.sort(key=lambda x: x[1], reverse=True)

    print(f"\n5. Top 10 highest-degree phones:")
    for node_id, deg in phone_degrees[:10]:
        is_phish = "⚠️" if G.nodes[node_id].get("is_phishing") else "  "
        print(f"   {is_phish} {node_id}: degree={deg}")

    print(f"\n{'='*60}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build NetworkX graph from synthetic data")
    parser.add_argument("--data-dir", default="data/raw", help="Directory with CSV files")
    args = parser.parse_args()

    G = build_graph(args.data_dir)
    stats = print_statistics(G)
    sanity_checks(G)

    # Save graph for inspection
    out_path = Path(args.data_dir).parent / "graph_stats.json"
    import json
    serializable = {
        "node_counts": stats["node_counts"],
        "edge_counts": stats["edge_counts"],
        "avg_degree": float(stats["avg_degree"]),
        "max_degree": int(stats["max_degree"]),
        "phishing_nodes": int(stats["phishing_nodes"]),
        "phishing_ratio": float(stats["phishing_ratio"]),
    }
    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"[build_graph] Stats saved to {out_path}")


if __name__ == "__main__":
    main()
