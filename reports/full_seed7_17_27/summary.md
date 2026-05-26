# Toy Diffusion Benchmark Evaluation

Runs evaluated: `full_seed7_baseline`, `full_seed17_replicate`, `full_seed27_replicate`.

## Runs

| run | seed | git commit |
| --- | --- | --- |
| full_seed7_baseline | 7 | not recorded (legacy run) |
| full_seed17_replicate | 17 | e2e214ec5e3ae4be03ccb092d2bbd1b4bc938d6c |
| full_seed27_replicate | 27 | e2e214ec5e3ae4be03ccb092d2bbd1b4bc938d6c |

Lower is better for all metrics. Ratios compare generated samples with the distance between
two independent real draws from the target distribution.

## Final Sample Summary

| method | sliced-W1 (mean +/- sd) | SW1 / floor | NN / floor |
| --- | --- | --- | --- |
| ddpm | 0.0223 +/- 0.0010 | 1.15 +/- 0.02x | 1.06 +/- 0.00x |
| flow | 0.0218 +/- 0.0008 | 1.15 +/- 0.05x | 1.18 +/- 0.00x |
| score | 0.0213 +/- 0.0013 | 1.12 +/- 0.13x | 1.09 +/- 0.01x |

## Per-Dataset Winners

| dataset | sliced-W1 winner | nearest-neighbor winner |
| --- | --- | --- |
| banana | ddpm | ddpm |
| broken_rings | flow | ddpm |
| checkerboard | flow | ddpm |
| eight_gaussians | ddpm | ddpm |
| flower | score | ddpm |
| funnel | score | ddpm |
| pinwheel | score | ddpm |
| sine_mixture | score | ddpm |

## Retrospective Snapshot Analysis

`55` of `72` method/dataset runs finish more than 5% worse
than their best evaluated stored snapshot by sliced-W1; the mean final/best ratio is `1.20x`.

## Saved Best Checkpoints

For the `48` new combinations with validation-selected checkpoints,
the mean final/selected ratio on independent evaluation samples is `1.11x`.
The saved selection improves final output by more than 5% in `25` cases,
worsens it by more than 5% in `5` cases, and exactly matches the
retrospective best step in `25` cases.

## Interpretation

Use sliced-W1 to measure global distribution coverage and symmetric nearest-neighbor
distance to expose local blur or off-manifold samples. A single metric can hide this tradeoff.
