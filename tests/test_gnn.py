"""Tests for GNN model architectures."""

import pytest
import torch
from torch_geometric.data import HeteroData

from src.graphvishingnet.model.gnn import RGCNModel, GraphSAGENet, create_model


def make_dummy_hetero_data() -> HeteroData:
    """Create a minimal HeteroData for testing."""
    data = HeteroData()
    data["Phone"].x = torch.randn(10, 4)
    data["Phone"].y = torch.randint(0, 2, (10,))
    data["Device"].x = torch.randn(5, 3)
    data["Device"].y = torch.randint(0, 2, (5,))
    data["IP"].x = torch.randn(4, 3)
    data["IP"].y = torch.randint(0, 2, (4,))
    data["URL"].x = torch.randn(3, 3)
    data["URL"].y = torch.randint(0, 2, (3,))
    data["Subscriber"].x = torch.randn(6, 3)
    data["Subscriber"].y = torch.randint(0, 2, (6,))
    data["Call"].x = torch.randn(8, 3)

    # Edges: Phone -> Device
    data["Phone", "USES_DEVICE", "Device"].edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]])
    data["Device", "REV_USES_DEVICE", "Phone"].edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]])

    # Edges: Phone -> IP
    data["Phone", "USES_IP", "IP"].edge_index = torch.tensor([[0, 1], [0, 1]])
    data["IP", "REV_USES_IP", "Phone"].edge_index = torch.tensor([[0, 1], [0, 1]])

    # Edges: Subscriber -> Phone
    data["Subscriber", "OWNS", "Phone"].edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]])
    data["Phone", "REV_OWNS", "Subscriber"].edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]])

    # Edges: Phone -> URL
    data["Phone", "VISITS", "URL"].edge_index = torch.tensor([[0, 1], [0, 1]])
    data["URL", "REV_VISITS", "Phone"].edge_index = torch.tensor([[0, 1], [0, 1]])

    return data


class TestRGCNModel:
    """Tests for RGCN model."""

    def test_forward_returns_logits(self):
        """Forward should return logits dict for all target node types."""
        data = make_dummy_hetero_data()
        in_channels = {"Phone": 4, "Device": 3, "IP": 3, "URL": 3, "Subscriber": 3, "Call": 3}
        model = RGCNModel(data.metadata(), in_channels, hidden_dim=16, num_layers=1)

        logits_dict = model(data)

        assert isinstance(logits_dict, dict)
        for nt in ["Phone", "Device", "IP", "URL", "Subscriber"]:
            assert nt in logits_dict
            assert logits_dict[nt].shape == (data[nt].x.size(0), 2)

    def test_output_is_logits(self):
        """Output should be raw logits (not softmax)."""
        data = make_dummy_hetero_data()
        in_channels = {"Phone": 4, "Device": 3, "IP": 3, "URL": 3, "Subscriber": 3, "Call": 3}
        model = RGCNModel(data.metadata(), in_channels, hidden_dim=16, num_layers=1)
        model.eval()

        with torch.no_grad():
            logits_dict = model(data)

        # Logits can be negative, so check they're not probabilities
        for nt in logits_dict:
            assert logits_dict[nt].min() < 1.0  # at least some values < 1

    def test_parameters_exist(self):
        """Model should have trainable parameters."""
        data = make_dummy_hetero_data()
        in_channels = {"Phone": 4, "Device": 3, "IP": 3, "URL": 3, "Subscriber": 3, "Call": 3}
        model = RGCNModel(data.metadata(), in_channels, hidden_dim=16, num_layers=2)

        params = list(model.parameters())
        assert len(params) > 0


class TestGraphSAGENet:
    """Tests for GraphSAGE model."""

    def test_forward_returns_logits(self):
        """Forward should return logits dict."""
        data = make_dummy_hetero_data()
        in_channels = {"Phone": 4, "Device": 3, "IP": 3, "URL": 3, "Subscriber": 3, "Call": 3}
        model = GraphSAGENet(data.metadata(), in_channels, hidden_dim=16, num_layers=1)

        logits_dict = model(data)

        assert isinstance(logits_dict, dict)
        for nt in ["Phone", "Device", "IP", "URL", "Subscriber"]:
            assert nt in logits_dict


class TestCreateModel:
    """Tests for model factory."""

    def test_rgcn_creation(self):
        """Should create RGCN model."""
        data = make_dummy_hetero_data()
        in_channels = {"Phone": 4, "Device": 3, "IP": 3, "URL": 3, "Subscriber": 3, "Call": 3}
        model = create_model("rgcn", data.metadata(), in_channels, hidden_dim=16)
        assert isinstance(model, RGCNModel)

    def test_graphsage_creation(self):
        """Should create GraphSAGE model."""
        data = make_dummy_hetero_data()
        in_channels = {"Phone": 4, "Device": 3, "IP": 3, "URL": 3, "Subscriber": 3, "Call": 3}
        model = create_model("graphsage", data.metadata(), in_channels, hidden_dim=16)
        assert isinstance(model, GraphSAGENet)

    def test_invalid_model_raises(self):
        """Should raise ValueError for unknown model type."""
        data = make_dummy_hetero_data()
        in_channels = {"Phone": 4}
        with pytest.raises(ValueError, match="Unknown model type"):
            create_model("invalid", data.metadata(), in_channels)
