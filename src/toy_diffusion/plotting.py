from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .distributions import DistributionSpec


def _to_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


def scatter_plot(
    samples: torch.Tensor | np.ndarray,
    path: Path,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    arr = _to_numpy(samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
    ax.scatter(arr[:, 0], arr[:, 1], s=2, alpha=0.45, linewidths=0)
    ax.set_title(title)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout(pad=0.25)
    fig.savefig(path)
    plt.close(fig)


def ground_truth_grid(
    specs: list[DistributionSpec],
    samples: dict[str, torch.Tensor],
    path: Path,
) -> None:
    cols = min(4, len(specs))
    rows = int(np.ceil(len(specs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.1 * rows), dpi=150)
    axes_arr = np.atleast_1d(axes).reshape(rows, cols)
    for ax in axes_arr.ravel():
        ax.axis("off")
    for ax, spec in zip(axes_arr.ravel(), specs):
        arr = _to_numpy(samples[spec.name])
        ax.scatter(arr[:, 0], arr[:, 1], s=2, alpha=0.45, linewidths=0)
        ax.set_title(spec.name)
        ax.set_xlim(*spec.xlim)
        ax.set_ylim(*spec.ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("on")
    fig.tight_layout(pad=0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def comparison_grid(
    dataset_specs: list[DistributionSpec],
    real_samples: dict[str, torch.Tensor],
    generated: dict[tuple[str, str], np.ndarray],
    methods: list[str],
    path: Path,
) -> None:
    cols = 1 + len(methods)
    rows = len(dataset_specs)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.0 * rows), dpi=150)
    axes_arr = np.atleast_2d(axes)
    for r, spec in enumerate(dataset_specs):
        panels = [("real", _to_numpy(real_samples[spec.name]))]
        panels.extend((method, generated[(spec.name, method)]) for method in methods)
        for c, (title, arr) in enumerate(panels):
            ax = axes_arr[r, c]
            ax.scatter(arr[:, 0], arr[:, 1], s=2, alpha=0.45, linewidths=0)
            ax.set_xlim(*spec.xlim)
            ax.set_ylim(*spec.ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(spec.name, rotation=90)
    fig.tight_layout(pad=0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def learning_frame(
    spec: DistributionSpec,
    real_samples: torch.Tensor | np.ndarray,
    generated: dict[str, np.ndarray],
    methods: list[str],
    step: int,
    path: Path,
) -> None:
    cols = 1 + len(methods)
    fig, axes = plt.subplots(1, cols, figsize=(3.1 * cols, 3.2), dpi=150)
    axes_arr = np.atleast_1d(axes)
    panels = [("real", _to_numpy(real_samples))]
    panels.extend((method, generated[method]) for method in methods)
    for ax, (title, arr) in zip(axes_arr, panels):
        ax.scatter(arr[:, 0], arr[:, 1], s=2, alpha=0.45, linewidths=0)
        ax.set_title(title)
        ax.set_xlim(*spec.xlim)
        ax.set_ylim(*spec.ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{spec.name} - step {step}", y=0.99)
    fig.tight_layout(pad=0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def make_gif(frame_paths: list[Path], path: Path, fps: int = 2) -> None:
    if not frame_paths:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [Image.open(frame).convert("RGB") for frame in frame_paths]
    duration = max(1, int(1000 / fps))
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
    )
    for frame in frames:
        frame.close()
