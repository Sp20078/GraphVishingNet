"""
Neo4j Bulk Loader for GraphVishingNet

Loads the synthetic telecom graph into Neo4j Community Edition via the official
Python driver. Uses UNWIND-based batch operations for performance.

Prerequisites:
    docker compose up -d    # Start Neo4j

Usage:
    python -m src.graphvishingnet.neo4j.loader [--data-dir data/raw]
    python -m src.graphvishingnet.neo4j.loader --drop    # Clear database first
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "graphvishingnet")

BATCH_SIZE = 1000  # Rows per UNWIND batch


# ---------------------------------------------------------------------------
# Schema: Constraints & Indexes
# ---------------------------------------------------------------------------

SCHEMA_COMMANDS = [
    # Uniqueness constraints (also creates indexes)
    "CREATE CONSTRAINT phone_id_unique IF NOT EXISTS FOR (p:Phone) REQUIRE p.phone_id IS UNIQUE",
    "CREATE CONSTRAINT subscriber_id_unique IF NOT EXISTS FOR (s:Subscriber) REQUIRE s.subscriber_id IS UNIQUE",
    "CREATE CONSTRAINT device_id_unique IF NOT EXISTS FOR (d:Device) REQUIRE d.device_id IS UNIQUE",
    "CREATE CONSTRAINT ip_id_unique IF NOT EXISTS FOR (i:IP) REQUIRE i.ip_id IS UNIQUE",
    "CREATE CONSTRAINT url_id_unique IF NOT EXISTS FOR (u:URL) REQUIRE u.url_id IS UNIQUE",
    "CREATE CONSTRAINT call_id_unique IF NOT EXISTS FOR (c:Call) REQUIRE c.call_id IS UNIQUE",
    # Performance indexes for commonly queried fields
    "CREATE INDEX phone_msisdn IF NOT EXISTS FOR (p:Phone) ON (p.msisdn)",
    "CREATE INDEX phone_is_phishing IF NOT EXISTS FOR (p:Phone) ON (p.is_phishing)",
    "CREATE INDEX device_is_phishing IF NOT EXISTS FOR (d:Device) ON (d.is_phishing)",
    "CREATE INDEX ip_is_phishing IF NOT EXISTS FOR (i:IP) ON (i.is_phishing)",
    "CREATE INDEX url_is_phishing IF NOT EXISTS FOR (u:URL) ON (u.is_phishing)",
    "CREATE INDEX call_is_phishing IF NOT EXISTS FOR (c:Call) ON (c.is_phishing)",
    "CREATE INDEX call_day IF NOT EXISTS FOR (c:Call) ON (c.day)",
    "CREATE INDEX call_campaign IF NOT EXISTS FOR (c:Call) ON (c.campaign_id)",
]


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class Neo4jLoader:
    """Bulk-loads the telecom graph into Neo4j."""

    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER, password: str = NEO4J_PASSWORD):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        print(f"[neo4j] Connected to {uri}")

    def close(self):
        self.driver.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def verify_connectivity(self):
        """Verify Neo4j is reachable."""
        self.driver.verify_connectivity()
        print("[neo4j] Connectivity verified")

    def run_schema(self):
        """Create constraints and indexes."""
        print("[neo4j] Creating schema (constraints + indexes)...")
        with self.driver.session() as session:
            for cmd in SCHEMA_COMMANDS:
                try:
                    session.run(cmd)
                except Exception as e:
                    print(f"  [warn] Schema command failed (may already exist): {e}")
        print("[neo4j] Schema setup complete")

    def drop_all(self):
        """Clear the entire database."""
        print("[neo4j] Dropping all data...")
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("[neo4j] Database cleared")

    def load_nodes(self, label: str, df: pd.DataFrame, batch_size: int = BATCH_SIZE):
        """
        Bulk-load nodes using UNWIND batches.

        Args:
            label: Neo4j node label (e.g., "Phone", "Device")
            df: DataFrame with node data
            batch_size: Rows per UNWIND
        """
        if df.empty:
            print(f"  [skip] {label}: empty DataFrame")
            return

        # Convert all columns to native Python types for Neo4j compatibility
        records = df.to_dict("records")
        # Ensure booleans are native Python bool, not numpy.bool_
        for rec in records:
            for k, v in rec.items():
                if hasattr(v, "item"):
                    rec[k] = v.item()
                elif pd.isna(v):
                    rec[k] = None

        # Build property names from DataFrame columns (skip ID column used as key)
        # The first column is assumed to be the ID field
        id_col = df.columns[0]
        props = [c for c in df.columns if c != id_col]

        # Build UNWIND query
        prop_set = ", ".join([f"n.{p} = row.{p}" for p in props])
        query = f"""
        UNWIND $rows AS row
        CREATE (n:{label} {{ {id_col}: row.{id_col}, {prop_set} }})
        """

        total = 0
        with self.driver.session() as session:
            for i in range(0, len(records), batch_size):
                batch = records[i : i + batch_size]
                session.run(query, rows=batch)
                total += len(batch)

        print(f"  [load] {label}: {total:,} nodes loaded")

    def load_edges(self, rel_type: str, src_label: str, src_key: str,
                   tgt_label: str, tgt_key: str, df: pd.DataFrame,
                   batch_size: int = BATCH_SIZE):
        """
        Bulk-load relationships using UNWIND batches.

        Args:
            rel_type: Relationship type (e.g., "OWNS")
            src_label: Source node label
            src_key: Source node key property
            tgt_label: Target node label
            tgt_key: Target node key property
            df: DataFrame with src_key, tgt_key columns (plus optional properties)
        """
        if df.empty:
            print(f"  [skip] {rel_type}: empty DataFrame")
            return

        records = df.to_dict("records")
        for rec in records:
            for k, v in rec.items():
                if hasattr(v, "item"):
                    rec[k] = v.item()
                elif pd.isna(v):
                    rec[k] = None

        # Determine extra properties beyond the two key columns
        key_cols = {df.columns[0], df.columns[1]} if len(df.columns) >= 2 else {df.columns[0]}
        extra_cols = [c for c in df.columns if c not in key_cols]

        src_col = df.columns[0]
        tgt_col = df.columns[1]

        if extra_cols:
            extra_set = ", ".join([f"r.{c} = row.{c}" for c in extra_cols])
            query = f"""
            UNWIND $rows AS row
            MATCH (a:{src_label} {{{src_key}: row.{src_col}}})
            MATCH (b:{tgt_label} {{{tgt_key}: row.{tgt_col}}})
            CREATE (a)-[r:{rel_type}]->(b)
            SET {extra_set}
            """
        else:
            query = f"""
            UNWIND $rows AS row
            MATCH (a:{src_label} {{{src_key}: row.{src_col}}})
            MATCH (b:{tgt_label} {{{tgt_key}: row.{tgt_col}}})
            CREATE (a)-[r:{rel_type}]->(b)
            """

        total = 0
        with self.driver.session() as session:
            for i in range(0, len(records), batch_size):
                batch = records[i : i + batch_size]
                session.run(query, rows=batch)
                total += len(batch)

        print(f"  [load] {rel_type}: {total:,} relationships loaded")

    def get_stats(self) -> dict:
        """Query Neo4j for node/relationship counts."""
        stats = {}
        with self.driver.session() as session:
            # Node counts
            result = session.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS cnt")
            for record in result:
                stats[f"node_{record['label']}"] = record["cnt"]

            # Relationship counts
            result = session.run("MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS cnt")
            for record in result:
                stats[f"rel_{record['rel']}"] = record["cnt"]

            # Total
            result = session.run("MATCH (n) RETURN count(n) AS total_nodes")
            stats["total_nodes"] = result.single()["total_nodes"]
            result = session.run("MATCH ()-[r]->() RETURN count(r) AS total_rels")
            stats["total_rels"] = result.single()["total_rels"]

        return stats


# ---------------------------------------------------------------------------
# Main loader orchestration
# ---------------------------------------------------------------------------

def load_all(data_dir: str = "data/raw", drop: bool = False):
    """Load the complete graph into Neo4j."""
    data_dir = Path(data_dir)
    print(f"[neo4j] Loading graph from {data_dir}/")

    # Load CSVs
    print("[neo4j] Reading CSV files...")
    subscribers = pd.read_csv(data_dir / "subscribers.csv")
    phones = pd.read_csv(data_dir / "phones.csv")
    devices = pd.read_csv(data_dir / "devices.csv")
    ips = pd.read_csv(data_dir / "ips.csv")
    urls = pd.read_csv(data_dir / "urls.csv")
    calls = pd.read_csv(data_dir / "calls.csv", low_memory=False)
    phone_device = pd.read_csv(data_dir / "phone_device_links.csv")
    phone_ip = pd.read_csv(data_dir / "phone_ip_links.csv")
    phone_url = pd.read_csv(data_dir / "phone_url_links.csv")

    with Neo4jLoader() as loader:
        loader.verify_connectivity()

        if drop:
            loader.drop_all()

        # Schema
        t0 = time.time()
        loader.run_schema()
        print(f"  Schema created in {time.time() - t0:.1f}s")

        # Load nodes
        print("\n[neo4j] Loading nodes...")
        t0 = time.time()
        loader.load_nodes("Subscriber", subscribers)
        loader.load_nodes("Phone", phones)
        loader.load_nodes("Device", devices)
        loader.load_nodes("IP", ips)
        loader.load_nodes("URL", urls)
        loader.load_nodes("Call", calls)
        print(f"  Node loading: {time.time() - t0:.1f}s")

        # Load relationships
        print("\n[neo4j] Loading relationships...")
        t0 = time.time()

        # Subscriber -[OWNS]-> Phone
        owns_df = phones[["subscriber_id", "phone_id"]].copy()
        loader.load_edges("OWNS", "Subscriber", "subscriber_id", "Phone", "phone_id", owns_df)

        # Phone -[USES_DEVICE]-> Device
        loader.load_edges("USES_DEVICE", "Phone", "phone_id", "Device", "device_id", phone_device)

        # Phone -[USES_IP]-> IP
        loader.load_edges("USES_IP", "Phone", "phone_id", "IP", "ip_id", phone_ip)

        # Phone -[VISITS]-> URL
        loader.load_edges("VISITS", "Phone", "phone_id", "URL", "url_id", phone_url)

        # Call -[SOURCE]-> Phone, Call -[TARGET]-> Phone
        source_df = calls[["call_id", "source_phone"]].copy()
        target_df = calls[["call_id", "target_phone"]].copy()
        loader.load_edges("SOURCE", "Call", "call_id", "Phone", "phone_id", source_df)
        loader.load_edges("TARGET", "Call", "call_id", "Phone", "phone_id", target_df)
        print(f"  Relationship loading: {time.time() - t0:.1f}s")

        # Stats
        print("\n[neo4j] Verifying loaded data...")
        stats = loader.get_stats()
        print(f"\n{'='*60}")
        print("NEO4J LOADED GRAPH")
        print(f"{'='*60}")
        for k, v in sorted(stats.items()):
            print(f"  {k:30s} {v:>10,}")
        print(f"{'='*60}\n")

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Load graph into Neo4j")
    parser.add_argument("--data-dir", default="data/raw", help="Directory with CSV files")
    parser.add_argument("--drop", action="store_true", help="Drop all data before loading")
    args = parser.parse_args()
    load_all(data_dir=args.data_dir, drop=args.drop)


if __name__ == "__main__":
    main()
