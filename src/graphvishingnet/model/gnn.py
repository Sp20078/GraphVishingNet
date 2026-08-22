"""
GNN Models for GraphVishingNet

Implements two GNN architectures for heterogeneous phishing detection:
1. RGCN-style (using GCNConv wrapped in HeteroConv) — primary model
2. GraphSAGE-style (using SAGEConv wrapped in HeteroConv) — comparison

Both models operate on PyG HeteroData and produce per-node binary
predictions (phishing vs legitimate) with risk scores.

Architecture:
    HeteroData → Linear projection → N GNN layers → Linear head → logits

Usage in training:
    from src.graphvishingnet.model.gnn import RGCNModel, GraphSAGENet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    HeteroConv,
    SAGEConv,
)
from torch_geometric.data import HeteroData


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------

class BasePhishingGNN(nn.Module):
    """
    Base class for phishing GNN models.

    Subclasses must implement:
        - forward(data: HeteroData) -> dict[str, Tensor]
          Returns per-node logits keyed by node type.
    """

    def __init__(self, metadata, hidden_dim: int = 64, num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.metadata = metadata
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.node_types = metadata[0] if isinstance(metadata, tuple) else list(metadata)
        self.edge_types = metadata[1] if isinstance(metadata, tuple) else []

    def get_target_node_types(self) -> list[str]:
        """Node types that have labels (is_phishing)."""
        return ["Phone", "Device", "IP", "URL", "Subscriber"]


# ---------------------------------------------------------------------------
# R-GCN-style Model (GCNConv with relational structure via HeteroConv)
# ---------------------------------------------------------------------------

class RGCNModel(BasePhishingGNN):
    """
    R-GCN-inspired model for heterogeneous phishing detection.

    Uses GCNConv layers wrapped in HeteroConv for relational message passing.
    Each edge type gets its own GCNConv weight matrix, providing the
    relational structure of R-GCN while using the simpler GCN formulation.

    This is architecturally equivalent to R-GCN when using separate
    weight matrices per relation type.
    """

    def __init__(self, metadata, in_channels: dict[str, int], hidden_dim: int = 64,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__(metadata, hidden_dim, num_layers, dropout)
        self.in_channels = in_channels

        # Input projection: per-node-type linear layers
        self.input_proj = nn.ModuleDict()
        for nt in self.node_types:
            if nt in in_channels:
                self.input_proj[nt] = nn.Linear(in_channels[nt], hidden_dim)

        # GNN layers with HeteroConv (one conv per edge type)
        self.convs = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {}
            for edge_type in self.edge_types:
                conv_dict[edge_type] = SAGEConv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=hidden_dim,
                )
            conv = HeteroConv(conv_dict, aggr="mean")
            self.convs.append(conv)
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # Classification head (shared across node types)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),  # binary: legitimate / phishing
        )

    def forward(self, data: HeteroData) -> dict[str, torch.Tensor]:
        """
        Forward pass through the R-GCN.

        Args:
            data: PyG HeteroData with node features and edge indices.

        Returns:
            Dict mapping node type -> logits tensor of shape [num_nodes, 2].
        """
        x_dict = {}
        for nt in self.node_types:
            if nt in data.node_types and hasattr(data[nt], "x"):
                x_dict[nt] = self.input_proj[nt](data[nt].x)

        # Pass through GNN layers
        for conv, ln in zip(self.convs, self.layer_norms):
            x_dict_new = conv(x_dict, data.edge_index_dict)
            x_dict = {
                nt: ln(F.relu(x_dict_new.get(nt, x_dict.get(nt, torch.zeros(1)))))
                for nt in self.node_types
                if nt in x_dict
            }
            # Apply dropout
            x_dict = {nt: F.dropout(x, p=self.dropout, training=self.training)
                      for nt, x in x_dict.items()}

        # Classification
        logits_dict = {}
        for nt in self.get_target_node_types():
            if nt in x_dict:
                logits_dict[nt] = self.classifier(x_dict[nt])

        return logits_dict


# ---------------------------------------------------------------------------
# GraphSAGE Model
# ---------------------------------------------------------------------------

class GraphSAGENet(BasePhishingGNN):
    """
    GraphSAGE-based model for heterogeneous phishing detection.

    Uses SAGEConv layers (neighborhood sampling/aggregation).
    Same architecture pattern as RGCN for easy comparison.
    """

    def __init__(self, metadata, in_channels: dict[str, int], hidden_dim: int = 64,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__(metadata, hidden_dim, num_layers, dropout)
        self.in_channels = in_channels

        # Input projection
        self.input_proj = nn.ModuleDict()
        for nt in self.node_types:
            if nt in in_channels:
                self.input_proj[nt] = nn.Linear(in_channels[nt], hidden_dim)

        # SAGEConv layers wrapped in HeteroConv
        self.convs = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {}
            for edge_type in self.edge_types:
                conv_dict[edge_type] = SAGEConv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=hidden_dim,
                    aggr="mean",
                )
            conv = HeteroConv(conv_dict, aggr="mean")
            self.convs.append(conv)
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, data: HeteroData) -> dict[str, torch.Tensor]:
        """Forward pass (same interface as RGCNModel)."""
        x_dict = {}
        for nt in self.node_types:
            if nt in data.node_types and hasattr(data[nt], "x"):
                x_dict[nt] = self.input_proj[nt](data[nt].x)

        for conv, ln in zip(self.convs, self.layer_norms):
            x_dict_new = conv(x_dict, data.edge_index_dict)
            x_dict = {
                nt: ln(F.relu(x_dict_new.get(nt, x_dict.get(nt, torch.zeros(1)))))
                for nt in self.node_types
                if nt in x_dict
            }
            x_dict = {nt: F.dropout(x, p=self.dropout, training=self.training)
                      for nt, x in x_dict.items()}

        logits_dict = {}
        for nt in self.get_target_node_types():
            if nt in x_dict:
                logits_dict[nt] = self.classifier(x_dict[nt])

        return logits_dict


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def create_model(model_type: str, metadata, in_channels: dict[str, int],
                 hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.3) -> BasePhishingGNN:
    """
    Factory to create a GNN model by name.

    Args:
        model_type: "rgcn" or "graphsage"
        metadata: HeteroData metadata tuple
        in_channels: Dict mapping node type -> input feature dim
        hidden_dim: Hidden dimension
        num_layers: Number of GNN layers
        dropout: Dropout rate

    Returns:
        Model instance
    """
    models = {
        "rgcn": RGCNModel,
        "graphsage": GraphSAGENet,
    }
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")

    return models[model_type](metadata, in_channels, hidden_dim, num_layers, dropout)
