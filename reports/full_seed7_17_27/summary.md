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
Using the balanced score, `43` runs finish more than 5% worse
than their best snapshot and the mean final/best ratio is `1.09x`.

## Saved Best Checkpoints

For the `48` new combinations with validation-selected checkpoints,
the mean final/selected ratio on independent evaluation samples is `1.11x`.
The saved selection improves final output by more than 5% in `25` cases,
worsens it by more than 5% in `5` cases, and exactly matches the
retrospective best step in `25` cases.
Measured by the balanced score, final/selected is `1.04x`, with
`19` improvements and `5` regressions over 5%.

## Replayed Selection Policies

The same stored snapshots are selected using validation references and scored on
independent references. The balanced score is
`0.50 * SW1/floor + 0.50 * NN/floor`.

| strategy | cases | heldout balanced score | final/selected | improved >5% | worsened >5% |
| --- | --- | --- | --- | --- | --- |
| sliced_w1_only | 72 | 0.9947 | 1.053x | 31 | 6 |
| balanced_normalized | 72 | 0.9917 | 1.055x | 30 | 4 |

| run | SW1 only | balanced | balanced - SW1 only |
| --- | --- | --- | --- |
| full_seed7_baseline | 0.9903 | 0.9886 | -0.0017 |
| full_seed17_replicate | 0.9873 | 0.9871 | -0.0003 |
| full_seed27_replicate | 1.0064 | 0.9993 | -0.0071 |

## Interpretation

Use sliced-W1 to measure global distribution coverage and symmetric nearest-neighbor
distance to expose local blur or off-manifold samples. A single metric can hide this tradeoff.
