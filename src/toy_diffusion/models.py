from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("time embedding dimension must be even")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float().view(-1, 1)
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(0, math.log(1000.0), half, device=t.device, dtype=t.dtype)
        )
        args = t * freqs.view(1, -1)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class FourierFeatures(nn.Module):
    def __init__(self, num_bands: int = 0, max_freq: float = 8.0) -> None:
        super().__init__()
        self.num_bands = num_bands
        if num_bands > 0:
            freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), num_bands))
        else:
            freqs = torch.empty(0)
        self.register_buffer("freqs", freqs)
        self.out_dim = 2 + 4 * num_bands

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_bands == 0:
            return x
        args = math.pi * x.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        features = [x, torch.sin(args).flatten(1), torch.cos(args).flatten(1)]
        return torch.cat(features, dim=1)


class TimeMLP(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        time_dim: int = 64,
        depth: int = 3,
        out_dim: int = 2,
        x_fourier_features: int = 0,
        x_fourier_max_freq: float = 8.0,
    ) -> None:
        super().__init__()
        self.time_embed = SinusoidalEmbedding(time_dim)
        self.x_embed = FourierFeatures(x_fourier_features, x_fourier_max_freq)
        layers: list[nn.Module] = []
        in_dim = self.x_embed.out_dim + time_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.SiLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x_emb = self.x_embed(x)
        emb = self.time_embed(t)
        return self.net(torch.cat([x_emb, emb], dim=1))
