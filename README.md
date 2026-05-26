# 2D Diffusion Toy Benchmarks

This workspace contains a compact benchmark for comparing three generative methods
on two-dimensional distributions:

- DDPM with discrete VP noise prediction
- Score-based diffusion with VP denoising score matching
- Flow matching with a Gaussian base distribution

The default configs include a few convergence helpers for these 2D problems:
Fourier features on `x`, EMA sampling, low-noise oversampling for DDPM/score,
and sliced minibatch OT coupling for flow matching.
The DDPM sampler uses the analytic posterior variance, while the score model
learns the VP score field and samples with a reverse-time VP SDE by default
(`score.sampler` can also be set to `probability_flow_ode` or `ddpm_ancestral`).
The default VP noise schedule ends near a Gaussian prior, with terminal
`alpha_bar` around `1e-3`.

The default full config runs all available toy distributions on CUDA.

## Environment

The requested conda environment path is:

```bash
/home/xiaohu/miniconda3/envs/examples
```

Activate it with:

```bash
conda activate examples
```

## Run

Full GPU run:

```bash
python scripts/run_experiments.py --config configs/full.yaml
```

Run in tmux with a live tqdm progress bar:

```bash
tmux new -s toy-full 'bash -lc "source /home/xiaohu/miniconda3/etc/profile.d/conda.sh && conda activate examples && cd /home/xiaohu/projects/examples && mkdir -p outputs && python scripts/run_experiments.py --config configs/full.yaml 2>&1 | tee outputs/full.log"'
```

By default the config limits PyTorch to 4 CPU threads via `torch_num_threads`,
while training runs on the GPU configured by `device: cuda`.

Run selected datasets or methods:

```bash
python scripts/run_experiments.py --config configs/full.yaml \
  --datasets eight_gaussians pinwheel \
  --methods ddpm flow
```

Override the random seed for replicated runs:

```bash
python scripts/run_experiments.py --config configs/full.yaml \
  --seed 17 \
  --out-dir outputs/full_seed17_replicate
```

Run the missing seed-17 and seed-27 replicates in tmux with live tqdm progress:

```bash
tmux new -s toy-seeds-17-27 'bash -lc "source /home/xiaohu/miniconda3/etc/profile.d/conda.sh && conda activate examples && cd /home/xiaohu/projects/examples && python scripts/run_experiments.py --config configs/full.yaml --seed 17 --out-dir outputs/full_seed17_replicate && python scripts/run_experiments.py --config configs/full.yaml --seed 27 --out-dir outputs/full_seed27_replicate"'
```

Control learning snapshots from the command line:

```bash
python scripts/run_experiments.py --config configs/full.yaml \
  --datasets eight_gaussians \
  --snapshot-every 250 \
  --snapshot-n 2000
```

## Outputs

Each run writes to `outputs/<run_name>/`, or to the directory passed with
`--out-dir`:

- `comparison_grid.png`: real samples plus generated samples for all methods
- `ground_truth_grid.png`: target distributions only
- `samples/*.png`: per-method scatter plots
- `samples/*.npy`: generated sample arrays
- `snapshots/<dataset>/<method>/step_*.png`: training snapshots
- `checkpoints/snapshots/<dataset>/<method>/step_*.pt`: restorable snapshot checkpoints
- `checkpoints/best/*.pt`: checkpoints selected by a normalized balance of distribution coverage and local fidelity
- `animations/<dataset>_learning.gif`: side-by-side learning animation
- `checkpoints/*.pt`: trained model checkpoints
- `metrics.jsonl`: training losses and metadata
- `selection_metrics.jsonl`: snapshot selection metric values

Evaluate one or more completed runs:

```bash
python scripts/evaluate_results.py \
  --runs outputs/full_seed7_baseline outputs/full_seed17_replicate outputs/full_seed27_replicate \
  --out-dir reports/full_seed7_17_27
```

The evaluation report combines sliced-Wasserstein distance for overall distribution
coverage with symmetric nearest-neighbor distance for local fidelity and outliers.
For future runs, best-checkpoint selection uses an equally weighted normalized
combination of these metrics; the report can replay this policy on stored snapshots.

Export samples from validation-selected best checkpoints:

```bash
python scripts/sample_checkpoints.py \
  --runs outputs/full_seed7_baseline outputs/full_seed17_replicate outputs/full_seed27_replicate \
  --checkpoint-kind best
```

This writes `best_samples/` inside each run, including per-method sample arrays,
scatter plots, and a best-checkpoint `comparison_grid.png`.

## Results

The three-seed baseline evaluation report is available at
[`reports/full_seed7_17_27/summary.md`](reports/full_seed7_17_27/summary.md).
It is generated from `outputs/full_seed7_baseline`,
`outputs/full_seed17_replicate`, and `outputs/full_seed27_replicate`.

### Visual Results

Best-checkpoint comparison grids:

| seed 7 | seed 17 | seed 27 |
| --- | --- | --- |
| ![seed 7 best comparison](assets/results/full_seed7_baseline_best_comparison.png) | ![seed 17 best comparison](assets/results/full_seed17_replicate_best_comparison.png) | ![seed 27 best comparison](assets/results/full_seed27_replicate_best_comparison.png) |

Final-checkpoint comparison grids:

- [seed 7 final comparison](assets/results/full_seed7_baseline_final_comparison.png)
- [seed 17 final comparison](assets/results/full_seed17_replicate_final_comparison.png)
- [seed 27 final comparison](assets/results/full_seed27_replicate_final_comparison.png)

Ground-truth grids:

- [seed 7 ground truth](assets/results/full_seed7_baseline_ground_truth.png)
- [seed 17 ground truth](assets/results/full_seed17_replicate_ground_truth.png)
- [seed 27 ground truth](assets/results/full_seed27_replicate_ground_truth.png)

Learning animations are stored under `assets/animations/<run>/`, with one GIF
per toy distribution.

Available distributions are:

- `eight_gaussians`
- `pinwheel`
- `checkerboard`
- `broken_rings`
- `banana`
- `funnel`
- `sine_mixture`
- `flower`
