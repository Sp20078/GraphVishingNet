"""Tests for the Neo4j loader module.

These tests require a running Neo4j instance (docker compose up -d).
They are marked with @pytest.mark.integration and skipped by default.
Run with: pytest tests/test_neo4j_loader.py -v -m integration
"""

import os
import tempfile

import pytest

# Skip all tests if Neo4j is not available
NEO4J_AVAILABLE = False
try:
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "graphvishingnet")),
    )
    driver.verify_connectivity()
    driver.close()
    NEO4J_AVAILABLE = True
except Exception:
    pass

pytestmark = pytest.mark.skipif(
    not NEO4J_AVAILABLE,
    reason="Neo4j not available — run 'docker compose up -d' first"
)


@pytest.fixture
def loader():
    """Create a Neo4jLoader connected to local Neo4j."""
    from src.graphvishingnet.neo4j.loader import Neo4jLoader
    with Neo4jLoader() as l:
        l.drop_all()
        yield l
        l.drop_all()


class TestNeo4jLoader:
    """Integration tests for Neo4j loader."""

    def test_connectivity(self, loader):
        """Should connect to Neo4j successfully."""
        loader.verify_connectivity()

    def test_schema_creation(self, loader):
        """Should create constraints and indexes without error."""
        loader.run_schema()

    def test_load_subscribers(self, loader):
        """Should load subscriber nodes."""
        import pandas as pd
        df = pd.DataFrame({
            "subscriber_id": ["SUB-TEST-001", "SUB-TEST-002"],
            "name": ["Alice", "Bob"],
            "age": [30, 25],
            "account_age_months": [12, 6],
            "is_phishing": [False, True],
        })
        loader.load_nodes("Subscriber", df)

        stats = loader.get_stats()
        assert stats["node_Subscriber"] == 2

    def test_load_relationships(self, loader):
        """Should load OWNS relationships between Subscriber and Phone."""
        import pandas as pd

        subs = pd.DataFrame({
            "subscriber_id": ["SUB-R-001"],
            "name": ["Test"],
            "age": [30],
            "account_age_months": [12],
            "is_phishing": [False],
        })
        phones = pd.DataFrame({
            "phone_id": ["PHN-R-001"],
            "msisdn": ["+15551234567"],
            "subscriber_id": ["SUB-R-001"],
            "is_phishing": [False],
        })
        owns = pd.DataFrame({
            "subscriber_id": ["SUB-R-001"],
            "phone_id": ["PHN-R-001"],
        })

        loader.load_nodes("Subscriber", subs)
        loader.load_nodes("Phone", phones)
        loader.load_edges("OWNS", "Subscriber", "subscriber_id", "Phone", "phone_id", owns)

        stats = loader.get_stats()
        assert stats["rel_OWNS"] == 1

    def test_get_stats(self, loader):
        """Should return statistics dictionary."""
        stats = loader.get_stats()
        assert "total_nodes" in stats
        assert "total_rels" in stats
