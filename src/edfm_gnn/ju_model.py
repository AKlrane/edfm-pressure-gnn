"""Ju-inspired MGN edge-state processors and K=8 Chebyshev graph LSTM.

Adaptation of arXiv:2306.09648 equations 9--12, not a reproduction: retain
the EDFM 36/15 features, width64, 3/2/1 multiscale processors, global attention,
interpolation and pressure-mean head. Raw physical edges are never modified.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from edfm_gnn.temporal_model import TemporalPressureGNN
from edfm_gnn.model import scatter_mean


class EdgeNodeBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(3*width, width), nn.ReLU(),
                                      nn.Linear(width, width), nn.LayerNorm(width))
        self.node_mlp = nn.Sequential(nn.Linear(2*width, width), nn.ReLU(),
                                      nn.Linear(width, width), nn.LayerNorm(width))

    def forward(self, nodes, edges, edge_index):
        src, dst = edge_index
        edges = edges + self.edge_mlp(torch.cat((nodes[dst], nodes[src], edges), -1))
        aggregate = torch.zeros_like(nodes)
        aggregate.index_add_(0, dst, edges)
        nodes = nodes + self.node_mlp(torch.cat((nodes, aggregate), -1))
        return nodes, edges


class Processor(nn.Module):
    def __init__(self, old_layers):
        super().__init__()
        width = old_layers[0].norm.normalized_shape[0]
        self.edge_encoder = copy.deepcopy(old_layers[0].edge_encoder)
        self.blocks = nn.ModuleList([EdgeNodeBlock(width) for _ in old_layers])
        # Transfer compatible linear weights only. The new sum aggregation and
        # edge-state recurrence change predictions; no equivalence is claimed.
        for block, old in zip(self.blocks, old_layers):
            for new_index, old_index in ((0,0),(2,2)):
                block.edge_mlp[new_index].load_state_dict(old.message_mlp[old_index].state_dict())
            for new_index, old_index in ((0,0),(2,4)):
                block.node_mlp[new_index].load_state_dict(old.update[old_index].state_dict())

    def forward(self, nodes, edge_index, edge_attr):
        edges = self.edge_encoder(edge_attr)
        for block in self.blocks:
            nodes, edges = block(nodes, edges, edge_index)
        return nodes


def symmetric_graph(edge_index, n, dtype):
    """Scaled symmetric normalized Laplacian with lambda_max=2: Lhat=-S.

The physical graph contains both directions. No geometry shortcuts, learned
attention links or self-loops enter this graph. Degree-zero Lhat is zero.
    """
    src, dst = edge_index
    degree = torch.zeros(n, device=edge_index.device, dtype=dtype)
    degree.index_add_(0, dst, torch.ones(len(dst), device=dst.device, dtype=dtype))
    inv = degree.clamp_min(1).rsqrt()
    return inv[src] * inv[dst]


def laplacian_scaled(values, edge_index, weight):
    src, dst = edge_index
    out = torch.zeros_like(values)
    out.index_add_(0, dst, -weight[:, None] * values[src])
    return out


class ChebGraphLSTM(nn.LSTMCell):
    def __init__(self, width, order=8):
        super().__init__(width, width)
        self.order = order
        self.cheb_x = nn.Parameter(torch.zeros(order-1, 4*width, width))
        self.cheb_h = nn.Parameter(torch.zeros(order-1, 4*width, width))
        self.output_peephole = nn.Parameter(torch.zeros(width))

    def convolve(self, x, coefficients, edge_index, weight):
        previous = x
        current = laplacian_scaled(x, edge_index, weight)
        out = F.linear(current, coefficients[0])
        for k in range(1, self.order-1):
            following = 2*laplacian_scaled(current, edge_index, weight)-previous
            out = out + F.linear(following, coefficients[k])
            previous, current = current, following
        return out

    def forward(self, x, hx, edge_index, weight):
        h, c = hx
        gates = F.linear(x, self.weight_ih, self.bias_ih)+F.linear(h, self.weight_hh, self.bias_hh)
        gates = gates+self.convolve(x,self.cheb_x,edge_index,weight)+self.convolve(h,self.cheb_h,edge_index,weight)
        i, f, g, o = gates.chunk(4, -1)
        cn = f.sigmoid()*c+i.sigmoid()*g.tanh()
        hn = (o+self.output_peephole*cn).sigmoid()*cn.tanh()
        return hn, cn


class JuMultiscalePressureGNN(TemporalPressureGNN):
    def __init__(self, parent_state=None, **architecture):
        super().__init__(36,15,**architecture)
        if parent_state is not None:
            self.load_state_dict(parent_state, strict=True)
        self.fine_processor = Processor(self.layers)
        self.coarse_processor = Processor(self.coarse_layers)
        self.post_processor = Processor(self.post_layers)
        del self.layers, self.coarse_layers, self.post_layers
        old = self.memory
        self.memory = ChebGraphLSTM(self.hidden_dim,8)
        missing, unexpected = self.memory.load_state_dict(old.state_dict(), strict=False)
        if set(missing)!={'cheb_x','cheb_h','output_peephole'} or unexpected:
            raise ValueError('Unexpected recurrent transfer mismatch')

    def forward(self, x, edge_index, edge_attr, boundary_mask, boundary_value,
                cluster, coarse_edge_index, coarse_edge_attr, coarse_descriptor,
                coarse_valid, steps=20, prolong_index=None, prolong_weight=None,
                free_matrix=None, fracture=None):
        if free_matrix is None or fracture is None:
            raise ValueError('Explicit physical node groups required')
        fm = free_matrix & ~boundary_mask
        if not bool(fm.any()) or bool((fm&fracture).any()):
            raise ValueError('Invalid node groups')
        weight = symmetric_graph(edge_index,len(x),x.dtype)
        p=x.new_zeros(len(x));h=x.new_zeros(len(x),self.hidden_dim);c=torch.zeros_like(h)
        x=(x-self.feature_mean)/self.feature_std
        desc=self.coarse_descriptor(coarse_descriptor)
        free_weight=fm.to(x.dtype);fracture_weight=fracture.to(x.dtype)
        free_count=free_weight.sum();fracture_count=fracture_weight.sum().clamp_min(1)

        def step(features,previous,hidden,cell,time_input):
            z=self.encoder(torch.cat((features,previous[:,None],time_input),1))
            z=self.fine_processor(z,edge_index,edge_attr)
            coarse=scatter_mean(z,cluster,len(coarse_valid))+desc
            coarse=self.coarse_processor(coarse,coarse_edge_index,coarse_edge_attr)
            coarse=self.global_context(coarse[None],src_key_padding_mask=~coarse_valid[None])[0]
            context=self.prolong_context(coarse,cluster,prolong_index,prolong_weight)
            z=self.spatial_norm(z+self.fusion(torch.cat((z,context),1)))
            z=self.post_processor(z,edge_index,edge_attr)
            hn,cn=self.memory(z,(hidden,cell),edge_index,weight)
            pressure=self.decoder(hn).squeeze(-1)
            if self.graph_mean_head:
                global_mean=self.mean_decoder(torch.cat(((hn*free_weight[:,None]).sum(0)/free_count,
                    (hn*fracture_weight[:,None]).sum(0)/fracture_count,time_input[0]))).squeeze(-1)
                pressure=pressure-(pressure*free_weight).sum()/free_count+global_mean
            pressure=torch.where(boundary_mask,boundary_value,pressure)
            return pressure,hn,cn
        output=[p]
        for t in range(1,steps+1):
            ti=x.new_full((len(x),1),t/self.time_scale_s)
            if self.training and self.checkpoint_spatial:
                p,h,c=checkpoint(step,x,p,h,c,ti,use_reentrant=False)
            else:p,h,c=step(x,p,h,c,ti)
            output.append(p)
        return torch.stack(output)
