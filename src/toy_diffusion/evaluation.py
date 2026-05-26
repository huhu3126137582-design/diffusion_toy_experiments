from __future__ import annotations

import numpy as np
import torch


def random_directions(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 2)).astype(np.float32)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    return directions / np.maximum(norms, 1e-8)


def sliced_wasserstein_1(
    samples: np.ndarray,
    reference: np.ndarray,
    directions: np.ndarray,
) -> float:
    if samples.shape != reference.shape:
        raise ValueError(
            f"sliced_wasserstein_1 expects equal sample shapes, got {samples.shape} and {reference.shape}"
        )
    sample_proj = np.asarray(samples, dtype=np.float32) @ directions.T
    reference_proj = np.asarray(reference, dtype=np.float32) @ directions.T
    distances = np.abs(np.sort(sample_proj, axis=0) - np.sort(reference_proj, axis=0))
    return float(distances.mean())


def symmetric_nearest_neighbor_distance(
    samples: np.ndarray,
    reference: np.ndarray,
    device: torch.device,
    chunk_size: int = 1024,
) -> float:
    sample_tensor = torch.as_tensor(samples, device=device, dtype=torch.float32)
    reference_tensor = torch.as_tensor(reference, device=device, dtype=torch.float32)

    def mean_min_distance(query: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        distances = []
        for start in range(0, query.shape[0], chunk_size):
            chunk = query[start : start + chunk_size]
            distances.append(torch.cdist(chunk, target).amin(dim=1).cpu())
        return torch.cat(distances).mean()

    sample_to_reference = mean_min_distance(sample_tensor, reference_tensor)
    reference_to_sample = mean_min_distance(reference_tensor, sample_tensor)
    return float(0.5 * (sample_to_reference + reference_to_sample))
