from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import yaml

# Import matplotlib before torch in this conda env so the env libstdc++ is loaded first.
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from toy_diffusion.distributions import get_distribution
from toy_diffusion.evaluation import (
    balanced_normalized_score,
    random_directions,
    sliced_wasserstein_1,
    symmetric_nearest_neighbor_distance,
)
from toy_diffusion.methods import TrainConfig, build_method
from toy_diffusion.plotting import (
    comparison_grid,
    ground_truth_grid,
    learning_frame,
    make_gif,
    scatter_plot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 2D toy diffusion benchmarks.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "full.yaml")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Override the configured random seed.")
    parser.add_argument("--steps", type=int, default=None, help="Override train.steps.")
    parser.add_argument("--sample-n", type=int, default=None, help="Override sample.n.")
    parser.add_argument("--snapshot-every", type=int, default=None, help="Override snapshots.every.")
    parser.add_argument("--snapshot-n", type=int, default=None, help="Override snapshots.n.")
    parser.add_argument("--no-animations", action="store_true", help="Disable GIF creation.")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def configure_torch_threads(config: dict) -> None:
    threads = int(config.get("torch_num_threads", 0) or 0)
    if threads > 0:
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(max(1, min(threads, 4)))


def isolated_target_samples(spec, n: int, device: torch.device, seed: int) -> np.ndarray:
    cuda_devices: list[int] = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        return spec.sampler(n, device).detach().cpu().numpy()


def current_git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.datasets is not None:
        config["datasets"] = args.datasets
    if args.methods is not None:
        config["methods"] = args.methods
    if args.seed is not None:
        config["seed"] = args.seed
    if args.steps is not None:
        config["train"]["steps"] = args.steps
    if args.sample_n is not None:
        config["sample"]["n"] = args.sample_n
    config.setdefault("snapshots", {})
    if args.snapshot_every is not None:
        config["snapshots"]["every"] = args.snapshot_every
        config["snapshots"]["enabled"] = args.snapshot_every > 0
    if args.snapshot_n is not None:
        config["snapshots"]["n"] = args.snapshot_n
    if args.no_animations:
        config["snapshots"]["make_gif"] = False

    set_seed(int(config["seed"]))
    configure_torch_threads(config)
    device = select_device(config["device"])
    out_dir = args.out_dir or ROOT / "outputs" / str(config["run_name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for dirname in ("samples", "checkpoints", "snapshots", "animations"):
        shutil.rmtree(out_dir / dirname, ignore_errors=True)
    for filename in ("comparison_grid.png", "ground_truth_grid.png", "best_checkpoints.json"):
        (out_dir / filename).unlink(missing_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    selection_metrics_path = out_dir / "selection_metrics.jsonl"
    for path in (metrics_path, selection_metrics_path):
        path.unlink(missing_ok=True)

    train_config = TrainConfig(**config["train"])
    sample_n = int(config["sample"]["n"])
    snapshot_config = config.get("snapshots", {})
    snapshot_enabled = bool(snapshot_config.get("enabled", False))
    snapshot_every = int(snapshot_config.get("every", 0) or 0)
    snapshot_n = int(snapshot_config.get("n", min(2000, sample_n)) or min(2000, sample_n))
    snapshot_make_gif = bool(snapshot_config.get("make_gif", True))
    snapshot_fps = int(snapshot_config.get("fps", 2) or 2)
    snapshot_save_checkpoints = bool(snapshot_config.get("save_checkpoints", True))
    dataset_specs = [get_distribution(name) for name in config["datasets"]]
    methods = list(config["methods"])
    evaluation_config = config.get("evaluation", {})
    selection_sw1_weight = float(evaluation_config.get("selection_sw1_weight", 0.5))
    if not 0.0 <= selection_sw1_weight <= 1.0:
        raise ValueError("evaluation.selection_sw1_weight must be in [0, 1]")
    selection_nn_n = min(
        snapshot_n,
        max(1, int(evaluation_config.get("nn_subsample_n", min(snapshot_n, 1024)))),
    )
    selection_directions = np.empty((0, 2), dtype=np.float32)
    selection_targets: dict[str, list[np.ndarray]] = {}
    selection_floors = {}
    if snapshot_enabled:
        selection_directions = random_directions(
            int(evaluation_config.get("directions", 256)),
            int(evaluation_config.get("seed", 20260526)),
        )
        selection_reference_draws = max(1, int(evaluation_config.get("reference_draws", 4)))
        if selection_reference_draws < 2:
            raise ValueError("evaluation.reference_draws must be at least 2 for normalized selection.")
        selection_targets = {
            spec.name: [
                isolated_target_samples(
                    spec,
                    snapshot_n,
                    device,
                    int(evaluation_config.get("seed", 20260526)) + 1000 * index + draw,
                )
                for draw in range(selection_reference_draws)
            ]
            for index, spec in enumerate(dataset_specs)
        }
        for spec in dataset_specs:
            targets = selection_targets[spec.name]
            pairs = list(combinations(range(len(targets)), 2))
            selection_floors[spec.name] = {
                "sliced_w1": float(
                    np.mean(
                        [
                            sliced_wasserstein_1(targets[left], targets[right], selection_directions)
                            for left, right in pairs
                        ]
                    )
                ),
                "nn_distance": float(
                    np.mean(
                        [
                            symmetric_nearest_neighbor_distance(
                                targets[left][:selection_nn_n],
                                targets[right][:selection_nn_n],
                                device,
                            )
                            for left, right in pairs
                        ]
                    )
                ),
            }
    best_checkpoints: dict[str, dict] = {}

    print(f"device: {device}")
    print(f"outputs: {out_dir}")
    print(f"datasets: {', '.join(spec.name for spec in dataset_specs)}")
    print(f"methods: {', '.join(methods)}")
    if snapshot_enabled:
        print(
            f"snapshots: every {snapshot_every} steps, n={snapshot_n}, "
            f"gifs={snapshot_make_gif}, checkpoints={snapshot_save_checkpoints}"
        )
        print(
            "selection: balanced normalized score "
            f"(sliced-W1 weight={selection_sw1_weight:.2f}, nn_n={selection_nn_n})"
        )

    run_meta = {
        "config": config,
        "device": str(device),
        "torch_num_threads": torch.get_num_threads(),
        "output_dir": str(out_dir),
        "git_commit": current_git_commit(),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    real_samples = {
        spec.name: spec.sampler(sample_n, device).detach().cpu()
        for spec in dataset_specs
    }
    ground_truth_grid(dataset_specs, real_samples, out_dir / "ground_truth_grid.png")

    generated: dict[tuple[str, str], np.ndarray] = {}
    snapshot_samples: dict[tuple[str, str, int], np.ndarray] = {}
    for spec in dataset_specs:
        for method_name in methods:
            method = build_method(method_name, config[method_name], train_config, device)

            def save_snapshot(step: int, trained_method, *, spec=spec, method_name=method_name) -> None:
                samples = trained_method.sample(snapshot_n).numpy()
                snapshot_samples[(spec.name, method_name, step)] = samples
                selection_sw1 = float(
                    np.mean(
                        [
                            sliced_wasserstein_1(samples, target, selection_directions)
                            for target in selection_targets[spec.name]
                        ]
                    )
                )
                selection_nn = float(
                    np.mean(
                        [
                            symmetric_nearest_neighbor_distance(
                                samples[:selection_nn_n],
                                target[:selection_nn_n],
                                device,
                            )
                            for target in selection_targets[spec.name]
                        ]
                    )
                )
                floor = selection_floors[spec.name]
                selection_score = balanced_normalized_score(
                    selection_sw1,
                    floor["sliced_w1"],
                    selection_nn,
                    floor["nn_distance"],
                    selection_sw1_weight,
                )
                record = {
                    "dataset": spec.name,
                    "method": method_name,
                    "step": step,
                    "metric": "balanced_normalized",
                    "value": selection_score,
                    "sliced_w1": selection_sw1,
                    "sliced_w1_over_floor": selection_sw1 / floor["sliced_w1"],
                    "nn_distance": selection_nn,
                    "nn_distance_over_floor": selection_nn / floor["nn_distance"],
                    "sliced_w1_weight": selection_sw1_weight,
                }
                with selection_metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, sort_keys=True) + "\n")
                snapshot_dir = out_dir / "snapshots" / spec.name / method_name
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                np.save(snapshot_dir / f"step_{step:06d}.npy", samples)
                scatter_plot(
                    samples,
                    snapshot_dir / f"step_{step:06d}.png",
                    f"{spec.name} / {method_name} / step {step}",
                    spec.xlim,
                    spec.ylim,
                )
                payload = trained_method.checkpoint_payload(spec.name)
                payload["step"] = step
                payload["selection_metric"] = record
                if snapshot_save_checkpoints:
                    checkpoint_dir = out_dir / "checkpoints" / "snapshots" / spec.name / method_name
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(payload, checkpoint_dir / f"step_{step:06d}.pt")
                key = f"{spec.name}/{method_name}"
                if key not in best_checkpoints or selection_score < best_checkpoints[key]["value"]:
                    best_dir = out_dir / "checkpoints" / "best"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(payload, best_dir / f"{spec.name}_{method_name}.pt")
                    best_checkpoints[key] = record

            method.train(
                spec.sampler,
                metrics_path,
                spec.name,
                snapshot_callback=save_snapshot if snapshot_enabled else None,
                snapshot_every=snapshot_every,
            )
            samples = method.sample(sample_n).numpy()
            generated[(spec.name, method_name)] = samples

            samples_dir = out_dir / "samples"
            samples_dir.mkdir(parents=True, exist_ok=True)
            np.save(samples_dir / f"{spec.name}_{method_name}.npy", samples)
            scatter_plot(
                samples,
                samples_dir / f"{spec.name}_{method_name}.png",
                f"{spec.name} / {method_name}",
                spec.xlim,
                spec.ylim,
            )
            ckpt_dir = out_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            final_payload = method.checkpoint_payload(spec.name)
            final_payload["step"] = train_config.steps
            torch.save(final_payload, ckpt_dir / f"{spec.name}_{method_name}.pt")

        if snapshot_enabled and snapshot_make_gif:
            step_sets = [
                {step for dataset, method, step in snapshot_samples if dataset == spec.name and method == method_name}
                for method_name in methods
            ]
            common_steps = sorted(set.intersection(*step_sets)) if step_sets else []
            frame_paths: list[Path] = []
            frame_dir = out_dir / "animations" / spec.name / "frames"
            for step in common_steps:
                generated_at_step = {
                    method_name: snapshot_samples[(spec.name, method_name, step)]
                    for method_name in methods
                }
                frame_path = frame_dir / f"step_{step:06d}.png"
                learning_frame(
                    spec,
                    real_samples[spec.name],
                    generated_at_step,
                    methods,
                    step,
                    frame_path,
                )
                frame_paths.append(frame_path)
            make_gif(frame_paths, out_dir / "animations" / f"{spec.name}_learning.gif", fps=snapshot_fps)

    comparison_grid(
        dataset_specs,
        real_samples,
        generated,
        methods,
        out_dir / "comparison_grid.png",
    )
    if best_checkpoints:
        (out_dir / "best_checkpoints.json").write_text(
            json.dumps(best_checkpoints, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    print(f"done: {out_dir / 'comparison_grid.png'}")


if __name__ == "__main__":
    main()
