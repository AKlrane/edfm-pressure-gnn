from __future__ import annotations

import torch
from torch import nn


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros(dim_size, src.size(-1), device=src.device, dtype=src.dtype)
    out.index_add_(0, index, src)
    count = torch.zeros(dim_size, 1, device=src.device, dtype=src.dtype)
    count.index_add_(0, index, torch.ones(src.size(0), 1, device=src.device, dtype=src.dtype))
    return out / count.clamp_min(1.0)


class GraphSAGELayer(nn.Module):
    """Mean-aggregation layer with joint receiver/sender/edge messages.

    Joint messages are learned latent vectors, not physical fluxes. Raw edge
    attributes stay fixed; no evolving edge state or conservation law is imposed.
    """

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def compute_messages(self, h: torch.Tensor, edge_index: torch.Tensor,
                         edge_attr: torch.Tensor, encoded_edge=None) -> torch.Tensor:
        src, dst = edge_index
        edge_h = self.edge_encoder(edge_attr) if encoded_edge is None else encoded_edge
        # Preserve each neighbor/edge pairing before aggregation. The receiving
        # node can affect how it interprets each incoming neighbor and connection.
        return self.message_mlp(torch.cat([h[dst], h[src], edge_h], dim=-1))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                encoded_edge=None) -> torch.Tensor:
        _, dst = edge_index
        message = self.compute_messages(h, edge_index, edge_attr, encoded_edge)
        neigh = scatter_mean(message, dst, h.size(0))
        dh = self.update(torch.cat([h, neigh], dim=-1))
        return self.norm(h + dh)


class GraphSAGERegressor(nn.Module):
    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 5,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList([
            GraphSAGELayer(hidden_dim, edge_dim, dropout)
            for _ in range(num_layers)
        ])
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return self.decoder(h).squeeze(-1)
