"""Tests for the graph construction module."""

import tempfile
from pathlib import Path

import networkx as nx
import pytest

from src.graphvishingnet.data.generate_data import generate_data
from src.graphvishingnet.graph.build_graph import build_graph


@pytest.fixture
def sample_graph():
    """Generate data and build graph in a temp directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_data(output_dir=tmpdir, seed=42)
        G = build_graph(data_dir=tmpdir)
        yield G, tmpdir


class TestGraphBuilder:
    """Tests for build_graph()."""

    def test_returns_multidigraph(self, sample_graph):
        """Graph should be a NetworkX MultiDiGraph."""
        G, _ = sample_graph
        assert isinstance(G, nx.MultiDiGraph)

    def test_has_all_node_types(self, sample_graph):
        """Graph should contain all 6 node types."""
        G, _ = sample_graph
        node_types = {d.get("node_type") for _, d in G.nodes(data=True)}
        expected = {"Phone", "Subscriber", "Device", "IP", "URL", "Call"}
        assert expected.issubset(node_types), f"Missing types: {expected - node_types}"

    def test_node_count_matches_data(self, sample_graph):
        """Node count should roughly match input data sizes."""
        G, _ = sample_graph
        phone_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "Phone")
        assert phone_nodes > 1000, f"Expected >1000 phone nodes, got {phone_nodes}"

    def test_has_all_edge_types(self, sample_graph):
        """Graph should have all edge types."""
        G, _ = sample_graph
        edge_types = {d.get("edge_type") for _, _, d in G.edges(data=True)}
        expected = {"OWNS", "USES_DEVICE", "USES_IP", "VISITS", "SOURCE", "TARGET"}
        assert expected.issubset(edge_types), f"Missing edge types: {expected - edge_types}"

    def test_edges_are_nonempty(self, sample_graph):
        """Graph should have edges."""
        G, _ = sample_graph
        assert G.number_of_edges() > 10000

    def test_phishing_nodes_exist(self, sample_graph):
        """Graph should have phishing-flagged nodes."""
        G, _ = sample_graph
        phishing = [n for n, d in G.nodes(data=True) if d.get("is_phishing")]
        assert len(phishing) > 50, f"Expected >50 phishing nodes, got {len(phishing)}"

    def test_phone_subscriber_edges(self, sample_graph):
        """Each phone should have exactly one OWNS edge from a subscriber."""
        G, _ = sample_graph
        for n, d in G.nodes(data=True):
            if d.get("node_type") == "Phone":
                in_edges = [
                    (u, data)
                    for u, _, data in G.in_edges(n, data=True)
                    if data.get("edge_type") == "OWNS"
                ]
                assert len(in_edges) == 1, f"Phone {n} has {len(in_edges)} OWNS edges"

    def test_call_edges_connect_phones(self, sample_graph):
        """Call nodes should have SOURCE and TARGET edges to Phone nodes."""
        G, _ = sample_graph
        call_count = 0
        for n, d in G.nodes(data=True):
            if d.get("node_type") == "Call":
                out = list(G.out_edges(n, data=True))
                edge_types = {data.get("edge_type") for _, _, data in out}
                assert "SOURCE" in edge_types, f"Call {n} missing SOURCE edge"
                assert "TARGET" in edge_types, f"Call {n} missing TARGET edge"
                # Verify targets are phones
                for _, target, data in out:
                    assert G.nodes[target].get("node_type") == "Phone"
                call_count += 1
                if call_count >= 100:
                    break  # Spot-check first 100 calls

    def test_graph_is_directed(self, sample_graph):
        """Graph should be directed."""
        G, _ = sample_graph
        assert G.is_directed()
