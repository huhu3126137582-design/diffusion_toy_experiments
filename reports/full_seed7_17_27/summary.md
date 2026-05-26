# Toy Diffusion Benchmark Evaluation

Runs evaluated: `full_seed7_baseline`, `full_seed17_replicate`, `full_seed27_replicate`.

## Runs

| run | seed | git commit |
| --- | --- | --- |
| full_seed7_baseline | 7 | 76c85d50f056185b2309611faf60962a858351c0 |
| full_seed17_replicate | 17 | 76c85d50f056185b2309611faf60962a858351c0 |
| full_seed27_replicate | 27 | 76c85d50f056185b2309611faf60962a858351c0 |

Lower is better for all metrics. Ratios compare generated samples with the distance between
two independent real draws from the target distribution.

## Final Sample Summary

| method | sliced-W1 (mean +/- sd) | SW1 / floor | NN / floor |
| --- | --- | --- | --- |
| ddpm | 0.0206 +/- 0.0005 | 1.07 +/- 0.07x | 1.04 +/- 0.00x |
| flow | 0.0218 +/- 0.0008 | 1.15 +/- 0.05x | 1.18 +/- 0.00x |
| score | 0.0228 +/- 0.0003 | 1.20 +/- 0.04x | 1.22 +/- 0.00x |

## Per-Dataset Winners

| dataset | sliced-W1 winner | nearest-neighbor winner |
| --- | --- | --- |
| banana | ddpm | ddpm |
| broken_rings | score | ddpm |
| checkerboard | ddpm | ddpm |
| eight_gaussians | ddpm | ddpm |
| flower | ddpm | ddpm |
| funnel | ddpm | ddpm |
| pinwheel | flow | ddpm |
| sine_mixture | flow | ddpm |

## Retrospective Snapshot Analysis

`57` of `72` method/dataset runs finish more than 5% worse
than their best evaluated stored snapshot by sliced-W1; the mean final/best ratio is `1.18x`.
Using the balanced score, `38` runs finish more than 5% worse
than their best snapshot and the mean final/best ratio is `1.07x`.

## Saved Best Checkpoints

For the `72` new combinations with validation-selected checkpoints,
the mean final/selected ratio on independent evaluation samples is `1.11x`.
The saved selection improves final output by more than 5% in `39` cases,
worsens it by more than 5% in `5` cases, and exactly matches the
retrospective best step in `36` cases.
Measured by the balanced score, final/selected is `1.04x`, with
`26` improvements and `4` regressions over 5%.

## Replayed Selection Policies

The same stored snapshots are selected using validation references and scored on
independent references. The balanced score is
`0.50 * SW1/floor + 0.50 * NN/floor`.

| strategy | cases | heldout balanced score | final/selected | improved >5% | worsened >5% |
| --- | --- | --- | --- | --- | --- |
| sliced_w1_only | 72 | 1.0092 | 1.038x | 24 | 6 |
| balanced_normalized | 72 | 1.0036 | 1.044x | 26 | 4 |

| run | SW1 only | balanced | balanced - SW1 only |
| --- | --- | --- | --- |
| full_seed7_baseline | 0.9973 | 0.9921 | -0.0052 |
| full_seed17_replicate | 1.0142 | 1.0157 | +0.0015 |
| full_seed27_replicate | 1.0160 | 1.0029 | -0.0131 |

## Interpretation

Use sliced-W1 to measure global distribution coverage and symmetric nearest-neighbor
distance to expose local blur or off-manifold samples. A single metric can hide this tradeoff.
