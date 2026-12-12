"""Multiscale, globally communicating GNN-LSTM pressure surrogate."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .model import GraphSAGELayer, scatter_mean


class TemporalPressureGNN(nn.Module):
    def __init__(self, in_dim, edge_dim, hidden_dim=64, num_layers=3,
                 time_scale_s=20.0, checkpoint_spatial=True, post_layers=1,
                 graph_mean_head=False):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim + 2, hidden_dim),
                                     nn.LayerNorm(hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList(
            [GraphSAGELayer(hidden_dim, edge_dim, 0.0) for _ in range(num_layers)])
        self.register_buffer("feature_mean", torch.zeros(in_dim))
        self.register_buffer("feature_std", torch.ones(in_dim))
        self.coarse_descriptor = nn.Linear(4, hidden_dim)
        self.coarse_layers = nn.ModuleList([
            GraphSAGELayer(hidden_dim, edge_dim + 1, 0.0) for _ in range(2)])
        block = nn.TransformerEncoderLayer(
            hidden_dim, 4, dim_feedforward=hidden_dim*2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True)
        # These attention links are learned communication, NOT added physical NNCs.
        self.global_context = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.fusion = nn.Sequential(nn.Linear(hidden_dim*2, hidden_dim),
                                    nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.spatial_norm = nn.LayerNorm(hidden_dim)
        if isinstance(post_layers, bool) or not isinstance(post_layers, int) or post_layers < 0:
            raise ValueError('post_layers must be a nonnegative integer')
        # Refine the interpolated context on the original fine graph. This uses
        # the same physical adjacency as the encoder, without adding NNCs.
        self.post_layers = nn.ModuleList([
            GraphSAGELayer(hidden_dim, edge_dim, 0.0) for _ in range(post_layers)])
        self.memory = nn.LSTMCell(hidden_dim, hidden_dim)
        self.decoder = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                     nn.Linear(hidden_dim, 1))
        self.graph_mean_head = bool(graph_mean_head)
        if self.graph_mean_head:
            # Predict one graph-wide free-matrix mean from recurrent state and
            # known time only. This is a learned decomposition, not a mass law.
            self.mean_decoder = nn.Sequential(
                nn.Linear(2 * hidden_dim + 1, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, 1))
        self.hidden_dim = hidden_dim
        self.time_scale_s = float(time_scale_s)
        self.checkpoint_spatial = checkpoint_spatial
        if self.time_scale_s <= 0:
            raise ValueError('time_scale_s must be positive')

    @staticmethod
    def prolong_context(coarse, cluster, prolong_index=None, prolong_weight=None):
        """Return coarse context at fine nodes using supplied interpolation weights."""
        if prolong_index is None:
            if prolong_weight is not None:
                raise ValueError('prolong_index and prolong_weight must be supplied together')
            return coarse[cluster]
        if prolong_weight is None:
            raise ValueError('prolong_index and prolong_weight must be supplied together')
        if prolong_index.shape != (len(cluster), 4) or prolong_weight.shape != prolong_index.shape:
            raise ValueError('prolongation indices and weights must both have shape (N, 4)')
        return (coarse[prolong_index] * prolong_weight[..., None]).sum(dim=1)

    def forward(self, x, edge_index, edge_attr, boundary_mask, boundary_value,
                cluster, coarse_edge_index, coarse_edge_attr, coarse_descriptor,
                coarse_valid, steps=20, prolong_index=None, prolong_weight=None,
                free_matrix=None, fracture=None):
        # Only initial pressure (zero after subtracting P0) and known controls enter.
        p = x.new_zeros(len(x))
        h = x.new_zeros(len(x), self.hidden_dim)
        c = torch.zeros_like(h)
        output = [p]
        if self.graph_mean_head:
            for name, mask in (('free_matrix', free_matrix), ('fracture', fracture)):
                if mask is None or mask.shape != (len(x),) or mask.dtype != torch.bool:
                    raise ValueError(f'{name} must be a boolean node mask when graph_mean_head is enabled')
            free_matrix = free_matrix & ~boundary_mask
            if not bool(free_matrix.any()):
                raise ValueError('graph_mean_head requires at least one unconstrained matrix node')
            if bool((free_matrix & fracture).any()):
                raise ValueError('free_matrix and fracture masks must not overlap')
            free_weight = free_matrix.to(x.dtype)
            fracture_weight = fracture.to(x.dtype)
            free_count = free_weight.sum()
            fracture_count = fracture_weight.sum().clamp_min(1.)
        x = (x - self.feature_mean) / self.feature_std
        # Static edge encodings are reused WITH their autograd graph intact.
        fine_edges = [layer.edge_encoder(edge_attr) for layer in self.layers]
        coarse_edges = [layer.edge_encoder(coarse_edge_attr) for layer in self.coarse_layers]
        post_edges = [layer.edge_encoder(edge_attr) for layer in self.post_layers]

        def spatial(features, previous, time_input, *encoded):
            z = self.encoder(torch.cat((features, previous[:, None], time_input), dim=1))
            for i, layer in enumerate(self.layers):
                z = layer(z, edge_index, edge_attr, encoded[i])
            coarse = scatter_mean(z, cluster, len(coarse_valid))
            coarse = coarse + self.coarse_descriptor(coarse_descriptor)
            for i, layer in enumerate(self.coarse_layers):
                coarse = layer(coarse, coarse_edge_index, coarse_edge_attr,
                               encoded[len(self.layers) + i])
            coarse = self.global_context(coarse[None],
                                         src_key_padding_mask=~coarse_valid[None])[0]
            context = self.prolong_context(coarse, cluster, prolong_index, prolong_weight)
            z = self.spatial_norm(z + self.fusion(torch.cat((z, context), dim=1)))
            offset = len(self.layers) + len(self.coarse_layers)
            for i, layer in enumerate(self.post_layers):
                z = layer(z, edge_index, edge_attr, encoded[offset + i])
            return z

        for t in range(1, steps + 1):
            time_input = x.new_full((len(x), 1), t / self.time_scale_s)
            if self.training and self.checkpoint_spatial:
                z = checkpoint(spatial, x, p, time_input, *fine_edges, *coarse_edges, *post_edges,
                               use_reentrant=False)
            else:
                z = spatial(x, p, time_input, *fine_edges, *coarse_edges, *post_edges)
            h, c = self.memory(z, (h, c))
            p = self.decoder(h).squeeze(-1)
            if self.graph_mean_head:
                free_context = (h * free_weight[:, None]).sum(dim=0) / free_count
                fracture_context = (h * fracture_weight[:, None]).sum(dim=0) / fracture_count
                graph_mean = self.mean_decoder(torch.cat((
                    free_context, fracture_context, time_input[0]), dim=0)).squeeze(-1)
                # The residual has zero free-matrix mean. Fractures retain their
                # relative offset; all nodes receive the same predicted mean.
                residual_mean = (p * free_weight).sum() / free_count
                p = p - residual_mean + graph_mean
            # Prescribed pressure is an input boundary condition, not a prediction.
            p = torch.where(boundary_mask, boundary_value, p)
            output.append(p)
        return torch.stack(output)
