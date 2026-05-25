from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch


Sampler = Callable[[int, torch.device], torch.Tensor]


@dataclass(frozen=True)
class DistributionSpec:
    name: str
    sampler: Sampler
    xlim: tuple[float, float] = (-3.2, 3.2)
    ylim: tuple[float, float] = (-3.2, 3.2)


def _rand_choice(weights: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    weights = weights.to(device=device, dtype=torch.float32)
    return torch.multinomial(weights / weights.sum(), n, replacement=True)


def eight_gaussians(n: int, device: torch.device) -> torch.Tensor:
    angles = torch.arange(8, device=device, dtype=torch.float32) * (2 * math.pi / 8)
    centers = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1) * 2.0
    labels = torch.randint(0, 8, (n,), device=device)
    x = centers[labels] + 0.08 * torch.randn(n, 2, device=device)
    return x / 1.5


def pinwheel(n: int, device: torch.device) -> torch.Tensor:
    classes = 5
    labels = torch.randint(0, classes, (n,), device=device)
    radial = 0.28 * torch.randn(n, device=device) + 1.0
    tangential = 0.08 * torch.randn(n, device=device)
    base_angles = labels.float() * 2 * math.pi / classes
    angles = base_angles + 1.8 * radial
    x = torch.stack([radial, tangential], dim=1)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    rotated = torch.stack(
        [x[:, 0] * cos_a - x[:, 1] * sin_a, x[:, 0] * sin_a + x[:, 1] * cos_a],
        dim=1,
    )
    return rotated * 1.8


def checkerboard(n: int, device: torch.device) -> torch.Tensor:
    x = torch.empty(n, 2, device=device)
    x[:, 0] = torch.rand(n, device=device) * 4.0 - 2.0
    row = torch.randint(0, 2, (n,), device=device, dtype=torch.float32)
    x[:, 1] = torch.rand(n, device=device) - row * 2.0
    x[:, 1] += (torch.floor(x[:, 0]) % 2.0)
    return x * 1.2


def broken_rings(n: int, device: torch.device) -> torch.Tensor:
    radii = torch.tensor([0.75, 1.35, 2.0], device=device)
    weights = torch.tensor([0.25, 0.40, 0.35], device=device)
    ring_id = _rand_choice(weights, n, device)

    intervals = torch.tensor(
        [
            [[0.10, 1.25], [2.20, 3.20], [4.10, 5.25]],
            [[0.65, 1.75], [2.85, 3.90], [5.10, 6.05]],
            [[0.00, 0.85], [1.55, 2.70], [3.75, 5.45]],
        ],
        device=device,
    )
    seg_id = torch.randint(0, intervals.shape[1], (n,), device=device)
    chosen = intervals[ring_id, seg_id]
    theta = chosen[:, 0] + torch.rand(n, device=device) * (chosen[:, 1] - chosen[:, 0])
    radius = radii[ring_id] + 0.055 * torch.randn(n, device=device)
    return torch.stack([radius * torch.cos(theta), radius * torch.sin(theta)], dim=1)


def banana(n: int, device: torch.device) -> torch.Tensor:
    x = torch.randn(n, device=device)
    y = 0.55 * (x**2 - 1.0) + 0.25 * torch.randn(n, device=device)
    return torch.stack([x, y], dim=1) * 1.2


def funnel(n: int, device: torch.device) -> torch.Tensor:
    y = 1.15 * torch.randn(n, device=device)
    x = torch.randn(n, device=device) * torch.exp(0.65 * y)
    out = torch.stack([x, y], dim=1)
    return torch.clamp(out, -4.0, 4.0) / 1.35


def sine_mixture(n: int, device: torch.device) -> torch.Tensor:
    modes = torch.randint(0, 3, (n,), device=device)
    x = torch.rand(n, device=device) * 2 * math.pi - math.pi
    phase = torch.tensor([0.0, 1.7, 3.6], device=device)[modes]
    offset = torch.tensor([-1.0, 0.0, 1.0], device=device)[modes] * 0.35
    y = torch.sin(1.7 * x + phase) + offset + 0.08 * torch.randn(n, device=device)
    return torch.stack([x / 1.5, y], dim=1)


def flower(n: int, device: torch.device) -> torch.Tensor:
    theta = torch.rand(n, device=device) * 2 * math.pi
    radius = 1.45 + 0.45 * torch.sin(6.0 * theta) + 0.06 * torch.randn(n, device=device)
    return torch.stack([radius * torch.cos(theta), radius * torch.sin(theta)], dim=1)


DISTRIBUTIONS: dict[str, DistributionSpec] = {
    "eight_gaussians": DistributionSpec("eight_gaussians", eight_gaussians, (-2.0, 2.0), (-2.0, 2.0)),
    "pinwheel": DistributionSpec("pinwheel", pinwheel, (-2.8, 2.8), (-2.8, 2.8)),
    "checkerboard": DistributionSpec("checkerboard", checkerboard, (-2.7, 2.7), (-2.7, 2.7)),
    "broken_rings": DistributionSpec("broken_rings", broken_rings, (-2.4, 2.4), (-2.4, 2.4)),
    "banana": DistributionSpec("banana", banana, (-3.2, 3.2), (-2.5, 3.0)),
    "funnel": DistributionSpec("funnel", funnel, (-3.2, 3.2), (-3.2, 3.2)),
    "sine_mixture": DistributionSpec("sine_mixture", sine_mixture, (-2.4, 2.4), (-1.8, 1.8)),
    "flower": DistributionSpec("flower", flower, (-2.2, 2.2), (-2.2, 2.2)),
}


def get_distribution(name: str) -> DistributionSpec:
    try:
        return DISTRIBUTIONS[name]
    except KeyError as exc:
        names = ", ".join(sorted(DISTRIBUTIONS))
        raise ValueError(f"Unknown distribution {name!r}. Available: {names}") from exc
