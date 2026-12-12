"""Variable-step pressure prediction with strict transfer from the Ju GNN."""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .ju_model import JuMultiscalePressureGNN, scatter_mean, symmetric_graph


INTEGER_TIMES_S = tuple(float(second) for second in range(21))
DENSE_TIMES_S = (
    tuple(tenth / 10 for tenth in range(11))
    + tuple(fifth / 5 for fifth in range(6, 26))
    + tuple(float(second) for second in range(6, 21))
)


def validated_times(times_s):
    """Accept trajectories beginning at zero with steps of at most one second."""
    times = tuple(float(value) for value in times_s)
    if len(times) < 2 or times[0] != 0 or not all(map(math.isfinite, times)):
        raise ValueError("Pressure rollout requires finite times beginning at zero")
    intervals = tuple(right - left for left, right in zip(times[:-1], times[1:], strict=True))
    if any(not 0 < interval <= 1. + 1e-8 for interval in intervals):
        raise ValueError("Pressure rollout requires 0 < dt <= 1 s at each step")
    return times, intervals


class VariableTimeJuGNN(JuMultiscalePressureGNN):
    """Condition on physical time and fractionally advance the pressure and memory."""

    STEP_WEIGHT_KEY = "log_step_size.weight"

    def __init__(self, parent_state=None, **architecture):
        super().__init__(parent_state, **architecture)
        self.log_step_size = nn.Linear(1, self.hidden_dim, bias=False)
        nn.init.zeros_(self.log_step_size.weight)

    def load_epoch26_state(self, source_state):
        """Load all original state keys, with a neutral step-size embedding."""
        expected = set(self.state_dict()) - {self.STEP_WEIGHT_KEY}
        if set(source_state) != expected:
            raise ValueError("Epoch-26 state keys differ from the expected full-network transfer")
        state = dict(source_state)
        state[self.STEP_WEIGHT_KEY] = torch.zeros_like(self.log_step_size.weight)
        return self.load_state_dict(state, strict=True)

    @classmethod
    def from_legacy(cls, legacy_model):
        """Create a trainable copy of the existing model's weights."""
        weight = next(legacy_model.parameters())
        result = cls(
            hidden_dim=legacy_model.hidden_dim,
            num_layers=len(legacy_model.fine_processor.blocks),
            time_scale_s=legacy_model.time_scale_s,
            checkpoint_spatial=legacy_model.checkpoint_spatial,
            post_layers=len(legacy_model.post_processor.blocks),
            graph_mean_head=legacy_model.graph_mean_head,
        ).to(device=weight.device, dtype=weight.dtype)
        result.load_epoch26_state(legacy_model.state_dict())
        return result.train(legacy_model.training)

    def forward(
        self, x, edge_index, edge_attr, boundary_mask, boundary_value, cluster,
        coarse_edge_index, coarse_edge_attr, coarse_descriptor, coarse_valid,
        steps=20, prolong_index=None, prolong_weight=None, free_matrix=None,
        fracture=None, *, times_s=None,
    ):
        if times_s is not None:
            times, intervals = validated_times(times_s)
            steps = len(intervals)
        if times_s is None or all(interval == 1. for interval in intervals):
            return super().forward(
                x, edge_index, edge_attr, boundary_mask, boundary_value, cluster,
                coarse_edge_index, coarse_edge_attr, coarse_descriptor, coarse_valid,
                steps=steps, prolong_index=prolong_index, prolong_weight=prolong_weight,
                free_matrix=free_matrix, fracture=fracture,
            )

        if free_matrix is None or fracture is None:
            raise ValueError("Explicit physical node groups required")
        fm = free_matrix & ~boundary_mask
        if not bool(fm.any()) or bool((fm & fracture).any()):
            raise ValueError("Invalid node groups")
        graph_weight = symmetric_graph(edge_index, len(x), x.dtype)
        pressure = x.new_zeros(len(x))
        hidden = x.new_zeros(len(x), self.hidden_dim)
        cell = torch.zeros_like(hidden)
        x = (x - self.feature_mean) / self.feature_std
        descriptors = self.coarse_descriptor(coarse_descriptor)
        free_weight = fm.to(x.dtype)
        fracture_weight = fracture.to(x.dtype)
        free_count = free_weight.sum()
        fracture_count = fracture_weight.sum().clamp_min(1)

        def step(features, previous, hidden_in, cell_in, time_input, interval):
            latent = self.encoder(torch.cat((features, previous[:, None], time_input), dim=1))
            if interval < 1.:
                log_interval = time_input.new_full((1, 1), math.log10(interval))
                latent = latent + self.log_step_size(log_interval)
            latent = self.fine_processor(latent, edge_index, edge_attr)
            coarse = scatter_mean(latent, cluster, len(coarse_valid)) + descriptors
            coarse = self.coarse_processor(coarse, coarse_edge_index, coarse_edge_attr)
            coarse = self.global_context(coarse[None], src_key_padding_mask=~coarse_valid[None])[0]
            context = self.prolong_context(coarse, cluster, prolong_index, prolong_weight)
            latent = self.spatial_norm(latent + self.fusion(torch.cat((latent, context), dim=1)))
            latent = self.post_processor(latent, edge_index, edge_attr)
            updated_hidden, updated_cell = self.memory(
                latent, (hidden_in, cell_in), edge_index, graph_weight
            )
            proposed = self.decoder(updated_hidden).squeeze(-1)
            if self.graph_mean_head:
                global_mean = self.mean_decoder(torch.cat((
                    (updated_hidden * free_weight[:, None]).sum(0) / free_count,
                    (updated_hidden * fracture_weight[:, None]).sum(0) / fracture_count,
                    time_input[0],
                ))).squeeze(-1)
                proposed = proposed - (proposed * free_weight).sum() / free_count + global_mean
            if interval < 1.:
                proposed = torch.lerp(previous, proposed, interval)
                updated_hidden = torch.lerp(hidden_in, updated_hidden, interval)
                updated_cell = torch.lerp(cell_in, updated_cell, interval)
            updated_pressure = torch.where(boundary_mask, boundary_value, proposed)
            return updated_pressure, updated_hidden, updated_cell

        output = [pressure]
        for time_s, interval in zip(times[1:], intervals, strict=True):
            time_input = x.new_full((len(x), 1), time_s / self.time_scale_s)
            inputs = (x, pressure, hidden, cell, time_input, min(interval, 1.))
            if self.training and self.checkpoint_spatial:
                pressure, hidden, cell = checkpoint(step, *inputs, use_reentrant=False)
            else:
                pressure, hidden, cell = step(*inputs)
            output.append(pressure)
        return torch.stack(output)
