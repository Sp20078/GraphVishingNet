"""Tests for feature extraction and PyG conversion."""

import tempfile

import numpy as np
import pytest
import torch

from src.graphvishingnet.data.generate_data import generate_data
from src.graphvishingnet.graph.build_graph import build_graph
from src.graphvishingnet.model.features import (
    build_hetero_data,
    normalize_features,
    split_data,
)


@pytest.fixture
def sample_hetero_data():
    """Generate data, build graph, and create HeteroData in a temp directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_data(output_dir=tmpdir, seed=42)
        G = build_graph(data_dir=tmpdir)
        data = build_hetero_data(G, data_dir=tmpdir)
        yield data, tmpdir


class TestNormalizeFeatures:
    """Tests for feature normalization."""

    def test_output_range(self):
        """Normalized features should be in [0, 1]."""
        import pandas as pd
        df = pd.DataFrame({"a": [1, 5, 10], "b": [100, 200, 300], "label": [0, 1, 0]})
        normalized, cols = normalize_features(df, exclude_cols=["label"])
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0

    def test_preserves_shape(self):
        """Output shape should match input numeric columns."""
        import pandas as pd
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "label": [0, 1]})
        normalized, cols = normalize_features(df, exclude_cols=["label"])
        assert normalized.shape == (2, 2)
        assert cols == ["a", "b"]


class TestHeteroData:
    """Tests for HeteroData construction."""

    def test_has_all_node_types(self, sample_hetero_data):
        """HeteroData should have all 6 node types."""
        data, _ = sample_hetero_data
        expected = {"Phone", "Device", "IP", "URL", "Call", "Subscriber"}
        assert set(data.node_types) == expected

    def test_has_all_edge_types(self, sample_hetero_data):
        """HeteroData should have all 6 original + 6 reverse edge types."""
        data, _ = sample_hetero_data
        assert len(data.edge_types) == 12

    def test_node_features_are_tensors(self, sample_hetero_data):
        """Node features should be float tensors."""
        data, _ = sample_hetero_data
        for nt in data.node_types:
            assert isinstance(data[nt].x, torch.Tensor)
            assert data[nt].x.dtype == torch.float32

    def test_node_labels_are_tensors(self, sample_hetero_data):
        """Node labels should be long tensors with 0/1 values."""
        data, _ = sample_hetero_data
        for nt in data.node_types:
            assert isinstance(data[nt].y, torch.Tensor)
            assert data[nt].y.dtype == torch.long
            assert set(data[nt].y.unique().tolist()).issubset({0, 1})

    def test_edge_indices_are_nonempty(self, sample_hetero_data):
        """Edge indices should have at least some edges."""
        data, _ = sample_hetero_data
        for et in data.edge_types:
            ei = data[et].edge_index
            assert ei.shape[0] == 2
            assert ei.shape[1] > 0, f"Edge type {et} has no edges"

    def test_edge_index_values_in_range(self, sample_hetero_data):
        """Edge index values should reference valid node indices."""
        data, _ = sample_hetero_data
        for (src, rel, tgt) in data.edge_types:
            ei = data[(src, rel, tgt)].edge_index
            n_src = data[src].x.size(0)
            n_tgt = data[tgt].x.size(0)
            assert ei[0].max() < n_src, f"Source index out of range for {rel}"
            assert ei[1].max() < n_tgt, f"Target index out of range for {rel}"

    def test_reverse_edges_match(self, sample_hetero_data):
        """Reverse edge indices should be flipped originals."""
        data, _ = sample_hetero_data
        # OWNS forward vs REV_OWNS reverse
        fwd = data["Subscriber", "OWNS", "Phone"].edge_index
        rev = data["Phone", "REV_OWNS", "Subscriber"].edge_index
        assert fwd.shape == rev.shape
        torch.testing.assert_close(fwd, rev.flip(0))

    def test_feature_dimensions(self, sample_hetero_data):
        """Feature dimensions should be positive."""
        data, _ = sample_hetero_data
        for nt in data.node_types:
            assert data[nt].x.shape[1] > 0


class TestSplitData:
    """Tests for train/val/test split."""

    def test_creates_masks(self, sample_hetero_data):
        """Split should create train/val/test masks for all node types."""
        data, _ = sample_hetero_data
        data = split_data(data)
        for nt in data.node_types:
            assert hasattr(data[nt], "train_mask")
            assert hasattr(data[nt], "val_mask")
            assert hasattr(data[nt], "test_mask")

    def test_masks_are_disjoint(self, sample_hetero_data):
        """Train/val/test masks should not overlap."""
        data, _ = sample_hetero_data
        data = split_data(data)
        for nt in data.node_types:
            total = data[nt].train_mask.sum() + data[nt].val_mask.sum() + data[nt].test_mask.sum()
            assert total == data[nt].x.size(0)

    def test_masks_cover_all_nodes(self, sample_hetero_data):
        """Every node should be in exactly one split."""
        data, _ = sample_hetero_data
        data = split_data(data)
        for nt in data.node_types:
            combined = data[nt].train_mask | data[nt].val_mask | data[nt].test_mask
            assert combined.all(), f"Not all {nt} nodes are in a split"
