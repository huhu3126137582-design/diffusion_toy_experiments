# 2D Diffusion Toy Experiments

This repository benchmarks three generative modeling methods on two-dimensional
toy distributions. The goal is to compare how well each method learns global
distribution coverage, local sample fidelity, and training dynamics on simple
but visually interpretable targets.

The compared methods are:

- **DDPM**: discrete VP diffusion trained with noise prediction
- **Score-based diffusion**: VP denoising score matching with reverse-time SDE sampling
- **Flow matching**: continuous flow matching from a Gaussian base distribution

The benchmark uses eight target distributions:

`eight_gaussians`, `pinwheel`, `checkerboard`, `broken_rings`, `banana`,
`funnel`, `sine_mixture`, and `flower`.

## What This Project Does

For each dataset and method, the experiment:

1. Samples target data from a known 2D distribution.
2. Trains a small time-conditioned MLP generative model.
3. Saves final samples, learning snapshots, checkpoints, and metrics.
4. Selects best checkpoints using a balanced validation score.
5. Evaluates results across three random seeds: `7`, `17`, and `27`.

The evaluation uses two complementary metrics:

- **Sliced-Wasserstein-1**: measures global distribution coverage.
- **Symmetric nearest-neighbor distance**: measures local fidelity and off-manifold samples.

Lower is better for all reported metrics.

## Visual Overview

The grids below compare real samples with the best selected samples from DDPM,
score-based diffusion, and flow matching. Each row is a toy distribution and each
column is one method.

| seed 7 | seed 17 | seed 27 |
| --- | --- | --- |
| ![seed 7 best comparison](assets/results/full_seed7_baseline_best_comparison.png) | ![seed 17 best comparison](assets/results/full_seed17_replicate_best_comparison.png) | ![seed 27 best comparison](assets/results/full_seed27_replicate_best_comparison.png) |

Final-checkpoint comparison grids:

| seed | final samples | ground truth |
| --- | --- | --- |
| 7 | [final comparison](assets/results/full_seed7_baseline_final_comparison.png) | [ground truth](assets/results/full_seed7_baseline_ground_truth.png) |
| 17 | [final comparison](assets/results/full_seed17_replicate_final_comparison.png) | [ground truth](assets/results/full_seed17_replicate_ground_truth.png) |
| 27 | [final comparison](assets/results/full_seed27_replicate_final_comparison.png) | [ground truth](assets/results/full_seed27_replicate_ground_truth.png) |

## Quantitative Results

Three-seed final-sample summary:

| method | sliced-W1, mean +/- sd | SW1 / floor | NN / floor |
| --- | --- | --- | --- |
| DDPM | 0.0206 +/- 0.0005 | 1.07 +/- 0.07x | 1.04 +/- 0.00x |
| Flow matching | 0.0218 +/- 0.0008 | 1.15 +/- 0.05x | 1.18 +/- 0.00x |
| Score diffusion | 0.0228 +/- 0.0003 | 1.20 +/- 0.04x | 1.22 +/- 0.00x |

Overall, DDPM gives the best average final-sample performance in this benchmark.
Flow matching is competitive on several structured distributions, while score
diffusion is useful as a VP score-model baseline.

Per-dataset winners:

| dataset | sliced-W1 winner | nearest-neighbor winner |
| --- | --- | --- |
| banana | DDPM | DDPM |
| broken_rings | Score diffusion | DDPM |
| checkerboard | DDPM | DDPM |
| eight_gaussians | DDPM | DDPM |
| flower | DDPM | DDPM |
| funnel | DDPM | DDPM |
| pinwheel | Flow matching | DDPM |
| sine_mixture | Flow matching | DDPM |

Best-checkpoint selection improved many runs compared with using only the final
training step:

| selection policy | cases | heldout balanced score | final / selected | improved >5% | worsened >5% |
| --- | --- | --- | --- | --- | --- |
| sliced-W1 only | 72 | 1.0092 | 1.038x | 24 | 6 |
| balanced normalized | 72 | 1.0036 | 1.044x | 26 | 4 |

The full evaluation report is available at
[`reports/full_seed7_17_27/summary.md`](reports/full_seed7_17_27/summary.md),
with detailed CSV outputs in [`reports/full_seed7_17_27/`](reports/full_seed7_17_27/).

## Learning Animations

The repository includes GIFs showing how samples evolve during training. A few
representative examples from seed 7 are shown below.

| checkerboard | broken rings |
| --- | --- |
| ![checkerboard learning](assets/animations/full_seed7_baseline/checkerboard_learning.gif) | ![broken rings learning](assets/animations/full_seed7_baseline/broken_rings_learning.gif) |

| pinwheel | sine mixture |
| --- | --- |
| ![pinwheel learning](assets/animations/full_seed7_baseline/pinwheel_learning.gif) | ![sine mixture learning](assets/animations/full_seed7_baseline/sine_mixture_learning.gif) |

All learning animations:

| run | animations |
| --- | --- |
| seed 7 | [eight gaussians](assets/animations/full_seed7_baseline/eight_gaussians_learning.gif), [pinwheel](assets/animations/full_seed7_baseline/pinwheel_learning.gif), [checkerboard](assets/animations/full_seed7_baseline/checkerboard_learning.gif), [broken rings](assets/animations/full_seed7_baseline/broken_rings_learning.gif), [banana](assets/animations/full_seed7_baseline/banana_learning.gif), [funnel](assets/animations/full_seed7_baseline/funnel_learning.gif), [sine mixture](assets/animations/full_seed7_baseline/sine_mixture_learning.gif), [flower](assets/animations/full_seed7_baseline/flower_learning.gif) |
| seed 17 | [eight gaussians](assets/animations/full_seed17_replicate/eight_gaussians_learning.gif), [pinwheel](assets/animations/full_seed17_replicate/pinwheel_learning.gif), [checkerboard](assets/animations/full_seed17_replicate/checkerboard_learning.gif), [broken rings](assets/animations/full_seed17_replicate/broken_rings_learning.gif), [banana](assets/animations/full_seed17_replicate/banana_learning.gif), [funnel](assets/animations/full_seed17_replicate/funnel_learning.gif), [sine mixture](assets/animations/full_seed17_replicate/sine_mixture_learning.gif), [flower](assets/animations/full_seed17_replicate/flower_learning.gif) |
| seed 27 | [eight gaussians](assets/animations/full_seed27_replicate/eight_gaussians_learning.gif), [pinwheel](assets/animations/full_seed27_replicate/pinwheel_learning.gif), [checkerboard](assets/animations/full_seed27_replicate/checkerboard_learning.gif), [broken rings](assets/animations/full_seed27_replicate/broken_rings_learning.gif), [banana](assets/animations/full_seed27_replicate/banana_learning.gif), [funnel](assets/animations/full_seed27_replicate/funnel_learning.gif), [sine mixture](assets/animations/full_seed27_replicate/sine_mixture_learning.gif), [flower](assets/animations/full_seed27_replicate/flower_learning.gif) |

## Repository Layout

```text
configs/
  full.yaml                     # default full benchmark config
scripts/
  run_experiments.py            # train models and write outputs
  evaluate_results.py           # compute evaluation metrics and reports
  sample_checkpoints.py         # sample saved final or best checkpoints
src/toy_diffusion/
  distributions.py              # toy target distributions
  methods.py                    # DDPM, score diffusion, flow matching
  models.py                     # time-conditioned MLP
  evaluation.py                 # sliced-W1 and NN metrics
  plotting.py                   # scatter plots, grids, GIFs
reports/full_seed7_17_27/       # three-seed evaluation report and CSVs
assets/                         # visual result images and learning GIFs
```

The raw experiment directory `outputs/` is intentionally ignored by Git because
it contains generated samples, checkpoints, snapshots, and other large artifacts.

## Installation

Create an environment with Python 3.11 or newer, then install the requirements:

```bash
pip install -r requirements.txt
```

For GPU runs, install the PyTorch build that matches your CUDA environment. See
the PyTorch installation selector if the default `pip` build is not suitable.

## Run Experiments

Run the full benchmark:

```bash
python scripts/run_experiments.py --config configs/full.yaml
```

The default full config uses CUDA and writes to `outputs/full/`.

Run selected datasets or methods:

```bash
python scripts/run_experiments.py --config configs/full.yaml \
  --datasets eight_gaussians pinwheel \
  --methods ddpm flow
```

Run a replicated seed:

```bash
python scripts/run_experiments.py --config configs/full.yaml \
  --seed 17 \
  --out-dir outputs/full_seed17_replicate
```

Control snapshot frequency:

```bash
python scripts/run_experiments.py --config configs/full.yaml \
  --datasets eight_gaussians \
  --snapshot-every 250 \
  --snapshot-n 2000
```

## Evaluate Results

Evaluate completed runs:

```bash
python scripts/evaluate_results.py \
  --runs outputs/full_seed7_baseline outputs/full_seed17_replicate outputs/full_seed27_replicate \
  --out-dir reports/full_seed7_17_27
```

Export samples from validation-selected best checkpoints:

```bash
python scripts/sample_checkpoints.py \
  --runs outputs/full_seed7_baseline outputs/full_seed17_replicate outputs/full_seed27_replicate \
  --checkpoint-kind best
```

## Output Files

Each run writes files under `outputs/<run_name>/`:

- `comparison_grid.png`: real samples plus generated samples for all methods
- `ground_truth_grid.png`: target distributions only
- `samples/*.png`: per-method scatter plots
- `samples/*.npy`: generated sample arrays
- `snapshots/<dataset>/<method>/step_*.png`: training snapshots
- `checkpoints/snapshots/<dataset>/<method>/step_*.pt`: restorable snapshot checkpoints
- `checkpoints/best/*.pt`: validation-selected best checkpoints
- `animations/<dataset>_learning.gif`: side-by-side learning animation
- `metrics.jsonl`: training losses and metadata
- `selection_metrics.jsonl`: snapshot selection metric values
