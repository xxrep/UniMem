import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class AdaptedLinear(nn.Module):
    def __init__(self, base, rank=0, alpha=1.0, dropout=0.0, delta_scale=1.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.encoder_active = False
        self.delta = None
        self.delta_scale = delta_scale
        if rank:
            self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.lora_scale = alpha / rank
            self.lora_dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.base(x)
        if self.encoder_active:
            h = self.lora_dropout(x) @ self.lora_a.to(x.dtype).T
            y = y + self.lora_scale * (h @ self.lora_b.to(x.dtype).T)
        if self.delta is not None:
            a, b = self.delta
            y = y + self.delta_scale * ((x @ a.transpose(-1, -2)) @ b)
        return y


class CheckpointedLayer(nn.Module):
    def __init__(self, layer, adapters):
        super().__init__()
        self.layer = layer
        self.adapters = adapters
        self.attention_type = layer.attention_type

    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self.layer(*args, **kwargs)
        state = [(m.encoder_active, m.delta) for m in self.adapters]

        def run(*inputs):
            for module, (active, delta) in zip(self.adapters, state):
                module.encoder_active, module.delta = active, delta
            return self.layer(*inputs, **kwargs)
        return checkpoint(run, *args, use_reentrant=False)


class ResidualMLP(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + F.silu(self.fc2(self.dropout(F.silu(self.fc1(self.norm(x))))))


class HyperModulator(nn.Module):
    def __init__(self, hidden_size, num_layers, shapes, rank, cond_dim, depth_dim, type_dim, head_dim, dropout):
        super().__init__()
        body = cond_dim + depth_dim + type_dim
        self.num_layers = num_layers
        self.shapes = dict(shapes)
        self.rank = rank
        self.condition = nn.Sequential(nn.Linear(hidden_size, cond_dim), nn.LayerNorm(cond_dim))
        self.depth = nn.Sequential(nn.Embedding(num_layers, depth_dim), nn.LayerNorm(depth_dim))
        self.module_type = nn.Sequential(nn.Embedding(len(self.shapes), type_dim), nn.LayerNorm(type_dim))
        self.trunk = nn.Sequential(
            nn.Linear(body, 4 * body), nn.SiLU(), nn.Dropout(dropout), nn.Linear(4 * body, body), nn.SiLU(),
            ResidualMLP(body, 4 * body, dropout),
            ResidualMLP(body, 4 * body, dropout),
            nn.LayerNorm(body), nn.Linear(body, head_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(head_dim, head_dim), nn.SiLU(),
        )
        self.heads = nn.ModuleDict()
        for name, (d_in, d_out) in self.shapes.items():
            head = nn.Linear(head_dim, rank * (d_in + d_out))
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            nn.init.uniform_(head.bias[: rank * d_in], -1 / math.sqrt(d_in), 1 / math.sqrt(d_in))
            self.heads[name] = head

    def forward(self, condition):
        batch, layers, device = condition.size(0), self.num_layers, condition.device
        c = self.condition(condition)[:, None].expand(batch, layers, -1)
        d = self.depth(torch.arange(layers, device=device))[None].expand(batch, layers, -1)
        deltas = {}
        for index, (name, (d_in, d_out)) in enumerate(self.shapes.items()):
            t = self.module_type(torch.full((batch, layers), index, device=device))
            w = self.heads[name](self.trunk(torch.cat([c, d, t], dim=-1)))
            a, b = w.split([self.rank * d_in, self.rank * d_out], dim=-1)
            deltas[name] = (a.view(batch, layers, self.rank, d_in), b.view(batch, layers, self.rank, d_out))
        return deltas
