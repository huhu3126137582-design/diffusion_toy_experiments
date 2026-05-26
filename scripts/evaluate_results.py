from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

# Import matplotlib before torch in this conda env so the env libstdc++ is loaded first.
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from toy_diffusion.distributions import get_distribution
from toy_diffusion.evaluation import (
    random_directions,
    sliced_wasserstein_1,
    symmetric_nearest_neighbor_distance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one or more toy benchmark runs.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run output directories.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for CSV and Markdown output.")
    parser.add_argument("--reference-draws", type=int, default=4)
    parser.add_argument("--directions", type=int, default=512)
    parser.add_argument("--eval-seed", type=int, default=20260526)
    parser.add_argument("--device", default="auto", help="Device for nearest-neighbor calculations.")
    parser.add_argument(
        "--no-snapshots",
        action="store_true",
        help="Skip snapshot quality evaluation and best-step summaries.",
    )
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def isolated_target_samples(name: str, n: int, device: torch.device, seed: int) -> np.ndarray:
    spec = get_distribution(name)
    cuda_devices: list[int] = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        return spec.sampler(n, device).detach().cpu().numpy()


def load_run(run_dir: Path) -> tuple[dict, list[str], list[str], int]:
    meta_path = run_dir / "run_config.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing run metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    config = meta["config"]
    return config, list(config["datasets"]), list(config["methods"]), int(config["seed"])


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def aggregate_final_metrics(final_rows: list[dict]) -> list[dict]:
    per_run: dict[tuple[str, int, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in final_rows:
        key = (row["run"], int(row["seed"]), row["method"])
        for metric in ("sliced_w1", "sliced_w1_over_floor", "nn_distance_over_floor"):
            per_run[key][metric].append(float(row[metric]))

    per_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (_, _, method), metrics in per_run.items():
        for metric, values in metrics.items():
            per_method[method][metric].append(float(np.mean(values)))

    rows = []
    for method in sorted(per_method):
        row: dict[str, str | int | float] = {
            "method": method,
            "runs": len(per_method[method]["sliced_w1"]),
        }
        for metric in ("sliced_w1", "sliced_w1_over_floor", "nn_distance_over_floor"):
            values = per_method[method][metric]
            row[f"mean_{metric}"] = float(np.mean(values))
            row[f"std_{metric}"] = float(np.std(values))
        rows.append(row)
    return rows


def evaluate_final_samples(
    runs: list[Path],
    directions: np.ndarray,
    reference_draws: int,
    eval_seed: int,
    device: torch.device,
) -> tuple[list[dict], dict[tuple[str, int], dict[str, float]]]:
    rows: list[dict] = []
    floors: dict[tuple[str, int], dict[str, float]] = {}
    for run_index, run_dir in enumerate(runs):
        _, datasets, methods, seed = load_run(run_dir)
        for dataset_index, dataset in enumerate(datasets):
            sample_path = run_dir / "samples" / f"{dataset}_{methods[0]}.npy"
            sample_n = int(np.load(sample_path, mmap_mode="r").shape[0])
            targets = [
                isolated_target_samples(
                    dataset,
                    sample_n,
                    device,
                    eval_seed + 100_000 * run_index + 1000 * dataset_index + draw,
                )
                for draw in range(reference_draws + 1)
            ]
            floor_sw1 = float(
                np.mean([sliced_wasserstein_1(targets[0], target, directions) for target in targets[1:]])
            )
            floor_nn = float(
                np.mean(
                    [
                        symmetric_nearest_neighbor_distance(targets[0], target, device)
                        for target in targets[1:]
                    ]
                )
            )
            floors[(str(run_dir), dataset_index)] = {
                "sliced_w1": floor_sw1,
                "nn_distance": floor_nn,
            }
            for method in methods:
                samples = np.load(run_dir / "samples" / f"{dataset}_{method}.npy")
                sw1 = float(
                    np.mean([sliced_wasserstein_1(samples, target, directions) for target in targets[1:]])
                )
                nn_distance = float(
                    np.mean(
                        [
                            symmetric_nearest_neighbor_distance(samples, target, device)
                            for target in targets[1:]
                        ]
                    )
                )
                rows.append(
                    {
                        "run": run_dir.name,
                        "seed": seed,
                        "dataset": dataset,
                        "method": method,
                        "sliced_w1": sw1,
                        "sliced_w1_over_floor": sw1 / floor_sw1,
                        "nn_distance": nn_distance,
                        "nn_distance_over_floor": nn_distance / floor_nn,
                        "reference_floor_sliced_w1": floor_sw1,
                        "reference_floor_nn_distance": floor_nn,
                    }
                )
    return rows, floors


def evaluate_snapshots(
    runs: list[Path],
    directions: np.ndarray,
    reference_draws: int,
    eval_seed: int,
    device: torch.device,
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    best_rows: list[dict] = []
    for run_index, run_dir in enumerate(runs):
        _, datasets, methods, seed = load_run(run_dir)
        for dataset_index, dataset in enumerate(datasets):
            for method in methods:
                snapshot_dir = run_dir / "snapshots" / dataset / method
                paths = sorted(snapshot_dir.glob("step_*.npy"))
                if not paths:
                    continue
                snapshot_n = int(np.load(paths[0], mmap_mode="r").shape[0])
                targets = [
                    isolated_target_samples(
                        dataset,
                        snapshot_n,
                        device,
                        eval_seed + 1_000_000 + 100_000 * run_index + 1000 * dataset_index + draw,
                    )
                    for draw in range(reference_draws)
                ]
                method_rows = []
                for path in paths:
                    step = int(path.stem.removeprefix("step_"))
                    samples = np.load(path)
                    sw1 = float(
                        np.mean([sliced_wasserstein_1(samples, target, directions) for target in targets])
                    )
                    record = {
                        "run": run_dir.name,
                        "seed": seed,
                        "dataset": dataset,
                        "method": method,
                        "step": step,
                        "sliced_w1": sw1,
                    }
                    rows.append(record)
                    method_rows.append(record)
                best = min(method_rows, key=lambda row: row["sliced_w1"])
                final = method_rows[-1]
                best_rows.append(
                    {
                        "run": run_dir.name,
                        "seed": seed,
                        "dataset": dataset,
                        "method": method,
                        "best_step": best["step"],
                        "best_sliced_w1": best["sliced_w1"],
                        "final_sliced_w1": final["sliced_w1"],
                        "final_over_best": final["sliced_w1"] / best["sliced_w1"],
                    }
                )
    return rows, best_rows


def evaluate_selected_checkpoints(snapshot_rows: list[dict], runs: list[Path]) -> list[dict]:
    lookup = {
        (row["run"], row["dataset"], row["method"], int(row["step"])): float(row["sliced_w1"])
        for row in snapshot_rows
    }
    rows = []
    for run_dir in runs:
        manifest_path = run_dir / "best_checkpoints.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config, _, _, seed = load_run(run_dir)
        final_step = int(config["train"]["steps"])
        for key, selection in manifest.items():
            dataset, method = key.split("/")
            selected_step = int(selection["step"])
            candidates = {
                step: value
                for (run, item_dataset, item_method, step), value in lookup.items()
                if run == run_dir.name and item_dataset == dataset and item_method == method
            }
            if selected_step not in candidates or final_step not in candidates:
                continue
            heldout_best_step = min(candidates, key=candidates.get)
            selected_value = candidates[selected_step]
            final_value = candidates[final_step]
            heldout_best_value = candidates[heldout_best_step]
            rows.append(
                {
                    "run": run_dir.name,
                    "seed": seed,
                    "dataset": dataset,
                    "method": method,
                    "selected_step": selected_step,
                    "selected_sliced_w1": selected_value,
                    "final_sliced_w1": final_value,
                    "final_over_selected": final_value / selected_value,
                    "heldout_best_step": heldout_best_step,
                    "heldout_best_sliced_w1": heldout_best_value,
                    "selected_matches_heldout_best": selected_step == heldout_best_step,
                }
            )
    return rows


def build_summary(
    final_rows: list[dict],
    best_rows: list[dict],
    selected_rows: list[dict],
    runs: list[Path],
) -> str:
    methods = sorted({row["method"] for row in final_rows})
    aggregate_rows = aggregate_final_metrics(final_rows)
    run_rows = []
    for run_dir in runs:
        meta = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        commit = meta.get("git_commit") or "not recorded (legacy run)"
        run_rows.append([run_dir.name, str(meta["config"]["seed"]), commit])
    ranking_rows = []
    for row in aggregate_rows:
        ranking_rows.append(
            [
                str(row["method"]),
                f"{row['mean_sliced_w1']:.4f} +/- {row['std_sliced_w1']:.4f}",
                f"{row['mean_sliced_w1_over_floor']:.2f} +/- {row['std_sliced_w1_over_floor']:.2f}x",
                f"{row['mean_nn_distance_over_floor']:.2f} +/- {row['std_nn_distance_over_floor']:.2f}x",
            ]
        )

    lines = [
        "# Toy Diffusion Benchmark Evaluation",
        "",
        "Runs evaluated: " + ", ".join(f"`{run.name}`" for run in runs) + ".",
        "",
        "## Runs",
        "",
        markdown_table(["run", "seed", "git commit"], run_rows),
        "",
        "Lower is better for all metrics. Ratios compare generated samples with the distance between",
        "two independent real draws from the target distribution.",
        "",
        "## Final Sample Summary",
        "",
        markdown_table(
            ["method", "sliced-W1 (mean +/- sd)", "SW1 / floor", "NN / floor"],
            ranking_rows,
        ),
    ]

    datasets = sorted({row["dataset"] for row in final_rows})
    dataset_rows = []
    for dataset in datasets:
        subset = [row for row in final_rows if row["dataset"] == dataset]
        sw1_mean = {
            method: np.mean([float(row["sliced_w1"]) for row in subset if row["method"] == method])
            for method in methods
        }
        nn_mean = {
            method: np.mean(
                [float(row["nn_distance_over_floor"]) for row in subset if row["method"] == method]
            )
            for method in methods
        }
        dataset_rows.append(
            [
                dataset,
                min(sw1_mean, key=sw1_mean.get),
                min(nn_mean, key=nn_mean.get),
            ]
        )
    lines.extend(
        [
            "",
            "## Per-Dataset Winners",
            "",
            markdown_table(["dataset", "sliced-W1 winner", "nearest-neighbor winner"], dataset_rows),
        ]
    )

    if best_rows:
        improved = [row for row in best_rows if float(row["final_over_best"]) > 1.05]
        mean_penalty = float(np.mean([float(row["final_over_best"]) for row in best_rows]))
        lines.extend(
            [
                "",
                "## Retrospective Snapshot Analysis",
                "",
                f"`{len(improved)}` of `{len(best_rows)}` method/dataset runs finish more than 5% worse",
                f"than their best evaluated stored snapshot by sliced-W1; the mean final/best ratio is `{mean_penalty:.2f}x`.",
            ]
        )

    if selected_rows:
        improved = [row for row in selected_rows if float(row["final_over_selected"]) > 1.05]
        worsened = [row for row in selected_rows if float(row["final_over_selected"]) < 0.95]
        matched = [row for row in selected_rows if row["selected_matches_heldout_best"]]
        mean_improvement = float(np.mean([float(row["final_over_selected"]) for row in selected_rows]))
        lines.extend(
            [
                "",
                "## Saved Best Checkpoints",
                "",
                f"For the `{len(selected_rows)}` new combinations with validation-selected checkpoints,",
                f"the mean final/selected ratio on independent evaluation samples is `{mean_improvement:.2f}x`.",
                f"The saved selection improves final output by more than 5% in `{len(improved)}` cases,",
                f"worsens it by more than 5% in `{len(worsened)}` cases, and exactly matches the",
                f"retrospective best step in `{len(matched)}` cases.",
            ]
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Use sliced-W1 to measure global distribution coverage and symmetric nearest-neighbor",
            "distance to expose local blur or off-manifold samples. A single metric can hide this tradeoff.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.reference_draws < 1:
        raise ValueError("--reference-draws must be at least 1")
    if args.directions < 1:
        raise ValueError("--directions must be at least 1")
    device = select_device(args.device)
    directions = random_directions(args.directions, args.eval_seed)
    final_rows, _ = evaluate_final_samples(
        args.runs,
        directions,
        args.reference_draws,
        args.eval_seed,
        device,
    )
    snapshot_rows: list[dict] = []
    best_rows: list[dict] = []
    selected_rows: list[dict] = []
    if not args.no_snapshots:
        snapshot_rows, best_rows = evaluate_snapshots(
            args.runs,
            directions,
            args.reference_draws,
            args.eval_seed,
            device,
        )
        selected_rows = evaluate_selected_checkpoints(snapshot_rows, args.runs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.out_dir / "final_metrics.csv",
        final_rows,
        [
            "run",
            "seed",
            "dataset",
            "method",
            "sliced_w1",
            "sliced_w1_over_floor",
            "nn_distance",
            "nn_distance_over_floor",
            "reference_floor_sliced_w1",
            "reference_floor_nn_distance",
        ],
    )
    write_csv(
        args.out_dir / "aggregate_metrics.csv",
        aggregate_final_metrics(final_rows),
        [
            "method",
            "runs",
            "mean_sliced_w1",
            "std_sliced_w1",
            "mean_sliced_w1_over_floor",
            "std_sliced_w1_over_floor",
            "mean_nn_distance_over_floor",
            "std_nn_distance_over_floor",
        ],
    )
    if snapshot_rows:
        write_csv(
            args.out_dir / "snapshot_metrics.csv",
            snapshot_rows,
            ["run", "seed", "dataset", "method", "step", "sliced_w1"],
        )
        write_csv(
            args.out_dir / "best_steps.csv",
            best_rows,
            [
                "run",
                "seed",
                "dataset",
                "method",
                "best_step",
                "best_sliced_w1",
                "final_sliced_w1",
                "final_over_best",
            ],
        )
        if selected_rows:
            write_csv(
                args.out_dir / "selected_checkpoints.csv",
                selected_rows,
                [
                    "run",
                    "seed",
                    "dataset",
                    "method",
                    "selected_step",
                    "selected_sliced_w1",
                    "final_sliced_w1",
                    "final_over_selected",
                    "heldout_best_step",
                    "heldout_best_sliced_w1",
                    "selected_matches_heldout_best",
                ],
            )
    summary = build_summary(final_rows, best_rows, selected_rows, args.runs)
    (args.out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"wrote: {args.out_dir}")


if __name__ == "__main__":
    main()
