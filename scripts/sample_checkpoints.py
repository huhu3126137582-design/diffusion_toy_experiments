from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from toy_diffusion.distributions import get_distribution
from toy_diffusion.methods import TrainConfig, build_method
from toy_diffusion.plotting import comparison_grid, ground_truth_grid, scatter_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample trained toy diffusion checkpoints.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run output directories.")
    parser.add_argument(
        "--checkpoint-kind",
        choices=("best", "final"),
        default="best",
        help="Use validation-selected best checkpoints or final checkpoints.",
    )
    parser.add_argument("--out-name", default=None, help="Output directory name inside each run.")
    parser.add_argument("--sample-n", type=int, default=None, help="Override config sample.n.")
    parser.add_argument("--device", default="auto", help="Sampling device.")
    parser.add_argument("--seed", type=int, default=20260526, help="Sampling seed.")
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_run_config(run_dir: Path) -> dict:
    meta_path = run_dir / "run_config.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing run metadata: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))["config"]


def checkpoint_path(run_dir: Path, dataset: str, method: str, checkpoint_kind: str) -> Path:
    if checkpoint_kind == "best":
        return run_dir / "checkpoints" / "best" / f"{dataset}_{method}.pt"
    return run_dir / "checkpoints" / f"{dataset}_{method}.pt"


def load_method_from_checkpoint(path: Path, device: torch.device):
    payload = torch.load(path, map_location=device)
    train_config = TrainConfig(**payload["train_config"])
    method = build_method(payload["method"], payload["config"], train_config, device)
    method.model.load_state_dict(payload["state_dict"])
    method.ema_state = payload.get("ema_state_dict")
    return payload, method


def sample_run(
    run_dir: Path,
    checkpoint_kind: str,
    out_name: str,
    sample_n: int | None,
    device: torch.device,
    seed: int,
) -> None:
    config = load_run_config(run_dir)
    datasets = list(config["datasets"])
    methods = list(config["methods"])
    specs = [get_distribution(name) for name in datasets]
    n = sample_n or int(config["sample"]["n"])

    out_dir = run_dir / out_name
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    real_samples = {spec.name: spec.sampler(n, device).detach().cpu() for spec in specs}
    ground_truth_grid(specs, real_samples, out_dir / "ground_truth_grid.png")

    generated: dict[tuple[str, str], np.ndarray] = {}
    manifest: dict[str, dict] = {
        "source_run": str(run_dir),
        "checkpoint_kind": checkpoint_kind,
        "sample_n": n,
        "seed": seed,
        "device": str(device),
        "checkpoints": {},
    }

    total = len(specs) * len(methods)
    for spec in tqdm(specs, desc=f"{run_dir.name}/{checkpoint_kind}", leave=False):
        for method_name in methods:
            path = checkpoint_path(run_dir, spec.name, method_name, checkpoint_kind)
            if not path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {path}")
            payload, method = load_method_from_checkpoint(path, device)
            samples = method.sample(n).numpy()
            generated[(spec.name, method_name)] = samples
            np.save(samples_dir / f"{spec.name}_{method_name}.npy", samples)
            title = f"{spec.name} / {method_name} / {checkpoint_kind} step {payload.get('step', 'unknown')}"
            scatter_plot(samples, samples_dir / f"{spec.name}_{method_name}.png", title, spec.xlim, spec.ylim)
            manifest["checkpoints"][f"{spec.name}/{method_name}"] = {
                "path": str(path),
                "step": payload.get("step"),
                "selection_metric": payload.get("selection_metric"),
            }
            tqdm.write(f"{run_dir.name}: sampled {spec.name}/{method_name} ({len(manifest['checkpoints'])}/{total})")

    comparison_grid(specs, real_samples, generated, methods, out_dir / "comparison_grid.png")
    (out_dir / "sample_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote: {out_dir}")


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    out_name = args.out_name or f"{args.checkpoint_kind}_samples"
    for run_index, run_dir in enumerate(args.runs):
        set_seed(args.seed + run_index)
        sample_run(
            run_dir,
            args.checkpoint_kind,
            out_name,
            args.sample_n,
            device,
            args.seed + run_index,
        )


if __name__ == "__main__":
    main()
