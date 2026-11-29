"""
Day 7: From-scratch Graph Neural Network (GNN) in pure PyTorch (no PyG).

Components:
  - scatter_sum, scatter_mean, scatter_max (using index_add & scatter_reduce)
  - MessagePassingLayer (ReLU(neighbor + embedded bond) -> sum -> MLP + residual)
  - BBBGNN (atom encoder -> k message-passing layers -> mean/max/sum readout -> MLP head)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_featurizer import ATOM_FEAT_DIM, BOND_FEAT_DIM


# =============================================================================
# 1. Pure-PyTorch Scatter Helpers
# =============================================================================

def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """
    Sum rows of `src` [M, F] into `dim_size` buckets specified by `index` [M].
    Returns a tensor of shape [dim_size, F].
    """
    out = torch.zeros((dim_size, src.size(1)), device=src.device, dtype=src.dtype)
    if src.numel() == 0:
        return out
    return out.index_add(0, index, src)


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """
    Average rows of `src` [M, F] into `dim_size` buckets specified by `index` [M].
    Safe against empty buckets via clamp(min=1.0).
    """
    total = scatter_sum(src, index, dim_size)
    ones = torch.ones((src.size(0), 1), device=src.device, dtype=src.dtype)
    counts = scatter_sum(ones, index, dim_size).clamp(min=1.0)
    return total / counts


def scatter_max(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """
    Element-wise maximum of rows of `src` [M, F] per bucket in `index` [M].
    Uses scatter_reduce(reduce='amax', include_self=False) so negative maxes are kept.
    """
    out = torch.zeros((dim_size, src.size(1)), device=src.device, dtype=src.dtype)
    if src.numel() == 0:
        return out
    expanded_idx = index.unsqueeze(1).expand(-1, src.size(1))
    return out.scatter_reduce(0, expanded_idx, src, reduce="amax", include_self=False)


# =============================================================================
# 2. Single Message-Passing Layer
# =============================================================================

class MessagePassingLayer(nn.Module):
    """
    One round of atom-bond message passing:
      1. Embed bond features into hidden_dim.
      2. Compute message = ReLU(h[src] + e_bond) for every directed edge src -> dst.
      3. Sum incoming messages per destination atom (scatter_sum).
      4. Update each atom via MLP([h, aggregated_messages]) + residual connection.
    """

    def __init__(self, hidden_dim: int, bond_feat_dim: int = BOND_FEAT_DIM, dropout: float = 0.2):
        super().__init__()
        self.bond_encoder = nn.Linear(bond_feat_dim, hidden_dim)
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = h.size(0)

        if edge_index.size(1) == 0:
            # Handle zero-edge molecules (like [Na+]) cleanly
            agg = torch.zeros_like(h)
        else:
            src, dst = edge_index[0], edge_index[1]
            bond_emb = self.bond_encoder(edge_attr)         # [E, H]
            messages = F.relu(h[src] + bond_emb)            # [E, H]
            agg = scatter_sum(messages, dst, dim_size=num_nodes)  # [N, H]

        # Combine atom's own state with summed neighbor messages, then residual + LayerNorm
        delta = self.update_mlp(torch.cat([h, agg], dim=-1))
        return self.norm(h + self.dropout(delta))


# =============================================================================
# 3. Full BBB-GNN Model
# =============================================================================

class BBBGNN(nn.Module):
    """
    Molecule-level binary classifier built from scratch in PyTorch:
      - Linear atom encoder -> LayerNorm -> ReLU
      - `num_layers` stacked MessagePassingLayers (default: 4)
      - Graph readout concatenating mean, max, and sum pooling -> [B, 3 * H]
      - Optional extra molecule-level features (for Day 10 descriptor ablation)
      - 2-layer MLP head outputting 1 logit per molecule -> shape [B]
    """

    def __init__(
        self,
        atom_feat_dim: int = ATOM_FEAT_DIM,
        bond_feat_dim: int = BOND_FEAT_DIM,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.2,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.extra_dim = extra_dim

        self.atom_encoder = nn.Sequential(
            nn.Linear(atom_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.layers = nn.ModuleList([
            MessagePassingLayer(hidden_dim, bond_feat_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        readout_dim = 3 * hidden_dim + extra_dim
        self.head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int | None = None,
    ) -> torch.Tensor:
        """
        Run message passing and pooling to return learned molecule embeddings
        of shape [B, 3 * hidden_dim]. (Also reused on Day 12 for t-SNE.)
        """
        if num_graphs is None:
            num_graphs = int(batch.max().item()) + 1

        h = self.atom_encoder(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        h_mean = scatter_mean(h, batch, dim_size=num_graphs)
        h_max = scatter_max(h, batch, dim_size=num_graphs)
        h_sum = scatter_sum(h, batch, dim_size=num_graphs)

        return torch.cat([h_mean, h_max, h_sum], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int | None = None,
        extra_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mol_emb = self.encode(x, edge_index, edge_attr, batch, num_graphs=num_graphs)
        if extra_feats is not None:
            mol_emb = torch.cat([mol_emb, extra_feats], dim=-1)

        # IMPORTANT: squeeze(-1) keeps shape [1] even when batch_size == 1
        logits = self.head(mol_emb).squeeze(-1)
        return logits