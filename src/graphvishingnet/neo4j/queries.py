"""
Example Cypher Queries for GraphVishingNet

Run these against Neo4j to verify the loaded graph and explore
phishing patterns. Can be used via the Python driver or pasted
into the Neo4j Browser (http://localhost:7474).

Usage:
    python -m src.graphvishingnet.neo4j.queries
"""

import os
from neo4j import GraphDatabase

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "graphvishingnet")


# ---------------------------------------------------------------------------
# Query definitions
# ---------------------------------------------------------------------------

QUERIES = [
    {
        "name": "Graph Overview",
        "description": "Count all node and relationship types",
        "cypher": """
            MATCH (n)
            RETURN labels(n)[0] AS label, count(*) AS count
            ORDER BY count DESC
        """,
    },
    {
        "name": "Shared Devices (Phishing)",
        "description": "Find phishing devices used by multiple phones",
        "cypher": """
            MATCH (p:Phone)-[:USES_DEVICE]->(d:Device)
            WHERE d.is_phishing = true
            WITH d, collect(p.phone_id) AS phones, count(p) AS cnt
            WHERE cnt > 1
            RETURN d.device_id, d.imei, d.model, cnt AS phone_count, phones
            ORDER BY cnt DESC
            LIMIT 15
        """,
    },
    {
        "name": "Shared IPs (Phishing)",
        "description": "Find phishing IPs used by multiple phones",
        "cypher": """
            MATCH (p:Phone)-[:USES_IP]->(i:IP)
            WHERE i.is_phishing = true
            WITH i, collect(p.phone_id) AS phones, count(p) AS cnt
            WHERE cnt > 1
            RETURN i.ip_id, i.address, cnt AS phone_count, phones
            ORDER BY cnt DESC
            LIMIT 15
        """,
    },
    {
        "name": "Popular Phishing URLs",
        "description": "URLs visited by many phones",
        "cypher": """
            MATCH (p:Phone)-[:VISITS]->(u:URL)
            WHERE u.is_phishing = true
            WITH u, collect(p.phone_id) AS visitors, count(p) AS cnt
            WHERE cnt > 3
            RETURN u.url_id, u.domain, cnt AS visitor_count, visitors
            ORDER BY cnt DESC
            LIMIT 15
        """,
    },
    {
        "name": "Campaign Call Clusters",
        "description": "Find dense calling groups among phishing phones",
        "cypher": """
            MATCH (c:Call)-[:SOURCE]->(src:Phone)-[:USES_DEVICE]->(d:Device)
            WHERE c.is_phishing = true AND d.is_phishing = true
            WITH src, d, count(c) AS call_count
            RETURN src.phone_id, src.msisdn, d.device_id, call_count
            ORDER BY call_count DESC
            LIMIT 15
        """,
    },
    {
        "name": "Phishing Phone Degree",
        "description": "Top phishing phones by total connections",
        "cypher": """
            MATCH (p:Phone)
            WHERE p.is_phishing = true
            OPTIONAL MATCH (p)-[r1]-()
            WITH p, count(r1) AS degree
            RETURN p.phone_id, p.msisdn, degree
            ORDER BY degree DESC
            LIMIT 10
        """,
    },
    {
        "name": "Legitimate vs Phishing Calls",
        "description": "Compare call volumes by type",
        "cypher": """
            MATCH (c:Call)-[:SOURCE]->(src:Phone)
            RETURN
                c.is_phishing AS is_phishing,
                count(c) AS call_count,
                avg(c.duration_sec) AS avg_duration,
                count(DISTINCT src) AS unique_sources
            ORDER BY is_phishing
        """,
    },
    {
        "name": "Suspicious Subscriber Profile",
        "description": "Find subscribers connected to phishing activity",
        "cypher": """
            MATCH (s:Subscriber)-[:OWNS]->(p:Phone)
            WHERE p.is_phishing = true
            WITH s, collect(p.phone_id) AS phones, count(p) AS phone_count
            RETURN s.subscriber_id, s.name, s.age, phone_count, phones
            ORDER BY phone_count DESC
            LIMIT 10
        """,
    },
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_queries(uri: str = NEO4J_URI, user: str = NEO4J_USER, password: str = NEO4J_PASSWORD):
    """Run all example queries and print results."""
    driver = GraphDatabase.driver(uri, auth=(user, password))
    print(f"[queries] Connected to {uri}")

    try:
        driver.verify_connectivity()
    except Exception as e:
        print(f"[queries] Cannot connect to Neo4j: {e}")
        print("[queries] Make sure Neo4j is running: docker compose up -d")
        return

    with driver.session() as session:
        for i, q in enumerate(QUERIES, 1):
            print(f"\n{'='*60}")
            print(f"Query {i}: {q['name']}")
            print(f"{q['description']}")
            print(f"{'='*60}")
            print(f"Cypher:\n{q['cypher'].strip()}\n")

            try:
                result = session.run(q["cypher"])
                records = list(result)
                if records:
                    # Print as table
                    keys = list(records[0].keys())
                    # Calculate column widths
                    widths = {k: len(k) for k in keys}
                    for rec in records:
                        for k in keys:
                            val = str(rec[k])
                            widths[k] = max(widths[k], min(len(val), 60))

                    # Header
                    header = " | ".join(k.ljust(widths[k]) for k in keys)
                    print(header)
                    print("-" * len(header))

                    # Rows
                    for rec in records[:15]:  # Limit output
                        row = " | ".join(str(rec[k])[:widths[k]].ljust(widths[k]) for k in keys)
                        print(row)

                    if len(records) > 15:
                        print(f"  ... ({len(records)} total rows)")
                else:
                    print("  (no results)")

            except Exception as e:
                print(f"  [error] {e}")

    driver.close()
    print(f"\n[queries] Done.")


# ---------------------------------------------------------------------------
# Print Cypher for manual use
# ---------------------------------------------------------------------------

def print_cypher_scripts():
    """Print all Cypher queries for copy-pasting into Neo4j Browser."""
    print("\n" + "="*60)
    print("CYPHER QUERIES FOR NEO4J BROWSER")
    print("Paste these into http://localhost:7474")
    print("="*60 + "\n")

    for i, q in enumerate(QUERIES, 1):
        print(f"// --- Query {i}: {q['name']} ---")
        print(f"// {q['description']}")
        print(q["cypher"].strip())
        print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import sys
    if "--cypher" in sys.argv:
        print_cypher_scripts()
    else:
        run_queries()


if __name__ == "__main__":
    main()
