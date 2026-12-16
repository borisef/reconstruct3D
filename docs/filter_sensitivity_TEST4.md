# Trajectory-filter sensitivity on TEST4 (causal filter)

- Scenario: `inputs/TEST4`, first **7121** frames, **3** noise realisations (seed 0).
- Per-frame solve: **joint constrained**, weights **[0.5, 1]**.
- Noise: **2D 3 px**, **velocity 3°** (range exact).
- Filter: **causal / forward-only** (forward Kalman, trailing polynomial window).
- Accepted frames (per trial): ~6096; rejected/gap frames filled by prediction.

**Unfiltered baseline (Computed → GT):** 2D = **3.29 px**, 3D = **2.717 m**.

## Recommendations

**Recommended for minimum 2D error to GT: `poly w9d1 | filter`**

- 2D error to GT: **3.02 px** (baseline 3.29, Δ +8.2%)
- 3D error to GT: **2.634 m** (baseline 2.717, Δ +3.1%)

Set Filter Params:
  - method = poly
  - geometry_mode = filter
  - channels = x,y,z,yaw,pitch,roll
  - window_size = 9
  - poly_degree = 1
  - process_noise_geom = 0.01
  - meas_noise_geom = 1.0

**Recommended for minimum 3D error to GT: `kal q=0.3 | constant`**

- 2D error to GT: **3.96 px** (baseline 3.29, Δ -20.4%)
- 3D error to GT: **2.549 m** (baseline 2.717, Δ +6.2%)

Set Filter Params:
  - method = kalman
  - geometry_mode = constant
  - channels = x,y,z,yaw,pitch,roll
  - process_noise_pos = 0.3
  - process_noise_ang = 0.3
  - meas_noise_pos_m = 2.0
  - meas_noise_ang_deg = 5.0

**Balanced (recommended default): `poly w9d1 | constant`**

The pure min-3D pick above (`kal q=0.3 | constant`) reaches 3D 2.549 m but pays a
large 2D penalty (3.96 px, −20%). The Pareto *knee* keeps essentially the same 3D
with a much smaller 2D cost, and gives the big dimension-error win (see below):

- 2D error to GT: **3.47 px** (baseline 3.29, Δ −5.7%)
- 3D error to GT: **2.561 m** (baseline 2.717, Δ +5.8% — within 0.012 m of the best)
- beats-noise: **82%** of frames

Set Filter Params:
  - method = poly
  - geometry_mode = constant
  - channels = x,y,z,yaw,pitch,roll
  - window_size = 9
  - poly_degree = 1

## Top 5 by 2D error

| config | 2D px | 3D m | Δ2D% | Δ3D% |
|---|---|---|---|---|
| poly w9d1 | filter   |   3.02 |  2.634 |   8.2 |   3.1 |
| poly w21d2 | filter  |   3.22 |  2.632 |   2.0 |   3.1 |
| kal q=3 | per_frame  |   3.23 |  2.716 |   1.7 |   0.0 |
| kal q=1 | per_frame  |   3.23 |  2.716 |   1.7 |   0.0 |
| kal q=10 | per_frame |   3.24 |  2.717 |   1.4 |   0.0 |

## Top 5 by 3D error

| config | 2D px | 3D m | Δ2D% | Δ3D% |
|---|---|---|---|---|
| kal q=0.3 | constant |   3.96 |  2.549 | -20.4 |   6.2 |
| kal q=1 | constant   |   4.01 |  2.549 | -21.9 |   6.2 |
| kal q=0.1 | constant |   3.91 |  2.549 | -19.0 |   6.2 |
| kal q=0.03 | constant |   3.86 |  2.549 | -17.3 |   6.2 |
| kal q=3 | constant   |   4.05 |  2.550 | -23.2 |   6.2 |

## Full results

| config | 2D px (±std) | 3D m (±std) | Δ2D% | Δ3D% | beatN% |
|---|---|---|---|---|---|
| kal q=0.03 | constant | 3.86 ± 0.04 | 2.549 ± 0.014 | -17.3 | +6.2 | 58.5 |
| kal q=0.03 | filter  | 3.32 ± 0.03 | 2.664 ± 0.012 | -0.9 | +2.0 | 67.6 |
| kal q=0.03 | per_frame | 3.36 ± 0.05 | 2.717 ± 0.018 | -2.1 | +0.0 | 68.2 |
| kal q=0.1 | constant | 3.91 ± 0.03 | 2.549 ± 0.014 | -19.0 | +6.2 | 55.8 |
| kal q=0.1 | filter   | 3.37 ± 0.03 | 2.664 ± 0.012 | -2.5 | +2.0 | 64.4 |
| kal q=0.1 | per_frame | 3.29 ± 0.04 | 2.717 ± 0.018 | -0.1 | +0.0 | 68.8 |
| kal q=0.3 | constant | 3.96 ± 0.02 | 2.549 ± 0.015 | -20.4 | +6.2 | 54.0 |
| kal q=0.3 | filter   | 3.41 ± 0.02 | 2.664 ± 0.012 | -3.8 | +1.9 | 62.3 |
| kal q=0.3 | per_frame | 3.25 ± 0.03 | 2.716 ± 0.019 | +1.1 | +0.0 | 69.7 |
| kal q=1 | constant   | 4.01 ± 0.01 | 2.549 ± 0.015 | -21.9 | +6.2 | 52.3 |
| kal q=1 | filter     | 3.46 ± 0.01 | 2.665 ± 0.013 | -5.2 | +1.9 | 60.3 |
| kal q=1 | per_frame  | 3.23 ± 0.02 | 2.716 ± 0.019 | +1.7 | +0.0 | 70.4 |
| kal q=3 | constant   | 4.05 ± 0.00 | 2.550 ± 0.015 | -23.2 | +6.2 | 51.4 |
| kal q=3 | filter     | 3.50 ± 0.01 | 2.666 ± 0.013 | -6.5 | +1.9 | 59.0 |
| kal q=3 | per_frame  | 3.23 ± 0.01 | 2.716 ± 0.019 | +1.7 | +0.0 | 71.4 |
| kal q=10 | constant  | 4.09 ± 0.00 | 2.550 ± 0.015 | -24.5 | +6.1 | 50.2 |
| kal q=10 | filter    | 3.54 ± 0.01 | 2.666 ± 0.013 | -7.8 | +1.9 | 57.5 |
| kal q=10 | per_frame | 3.24 ± 0.01 | 2.717 ± 0.019 | +1.4 | +0.0 | 72.2 |
| kal q=30 | constant  | 4.12 ± 0.00 | 2.551 ± 0.015 | -25.4 | +6.1 | 49.3 |
| kal q=30 | filter    | 3.57 ± 0.01 | 2.667 ± 0.013 | -8.7 | +1.9 | 56.6 |
| kal q=30 | per_frame | 3.26 ± 0.01 | 2.717 ± 0.019 | +1.0 | +0.0 | 72.9 |
| poly w5d1 | constant | 3.86 ± 0.07 | 2.557 ± 0.015 | -17.4 | +5.9 | 69.6 |
| poly w5d1 | filter   | 3.30 ± 0.09 | 2.672 ± 0.014 | -0.4 | +1.7 | 82.4 |
| poly w5d1 | per_frame | 4.17 ± 0.09 | 2.729 ± 0.017 | -26.9 | -0.4 | 60.5 |
| poly w9d1 | constant | 3.47 ± 0.08 | 2.561 ± 0.018 | -5.7 | +5.8 | 81.8 |
| poly w9d1 | filter   | 3.02 ± 0.11 | 2.634 ± 0.016 | +8.2 | +3.1 | 89.4 |
| poly w9d1 | per_frame | 4.45 ± 0.11 | 2.734 ± 0.018 | -35.5 | -0.6 | 61.7 |
| poly w5d2 | constant | 4.24 ± 0.06 | 2.561 ± 0.014 | -28.9 | +5.8 | 53.2 |
| poly w5d2 | filter   | 3.54 ± 0.06 | 2.710 ± 0.013 | -7.6 | +0.2 | 69.9 |
| poly w5d2 | per_frame | 3.77 ± 0.06 | 2.725 ± 0.017 | -14.6 | -0.3 | 60.8 |
| poly w9d2 | constant | 4.04 ± 0.04 | 2.562 ± 0.016 | -22.9 | +5.7 | 65.0 |
| poly w9d2 | filter   | 3.48 ± 0.06 | 2.682 ± 0.014 | -5.7 | +1.3 | 78.2 |
| poly w9d2 | per_frame | 4.19 ± 0.07 | 2.730 ± 0.018 | -27.5 | -0.5 | 59.3 |
| poly w15d2 | constant | 3.77 ± 0.08 | 2.563 ± 0.021 | -14.7 | +5.7 | 76.5 |
| poly w15d2 | filter  | 3.31 ± 0.12 | 2.653 ± 0.017 | -0.7 | +2.4 | 85.3 |
| poly w15d2 | per_frame | 4.49 ± 0.11 | 2.733 ± 0.020 | -36.6 | -0.6 | 60.4 |
| poly w21d2 | constant | 3.63 ± 0.06 | 2.563 ± 0.022 | -10.4 | +5.7 | 81.7 |
| poly w21d2 | filter  | 3.22 ± 0.11 | 2.632 ± 0.020 | +2.0 | +3.1 | 88.2 |
| poly w21d2 | per_frame | 4.69 ± 0.12 | 2.734 ± 0.021 | -42.6 | -0.6 | 61.0 |

## Reading the results

**Overall the gains are modest on the full TEST4 trajectory (single-digit %).** This
is expected and honest: the range is exact, the per-frame "joint constrained" solve
already fits the noisy 2D tightly, and the residual 3D error at TEST4's ~6 km range is
dominated by **correlated** depth/attitude error, not independent per-frame noise — so a
*causal* filter (no future frames, so it has lag through the maneuvers) has little to
remove. A calmer sub-segment improves more; the whole maneuvering track is the hard case.

What each lever actually does:

- **Geometry mode is the only lever that moves the 3D error.** `constant` (rigid-body
  median of BodyLength/WingsSpan/Alpha) gives 3D ≈ 2.549 m (−6.2%) at **every** pose
  setting; `filter` ≈ 2.66 m (−2%); `per_frame` ≈ 2.717 m (0%). It also cuts the
  **dimension** errors massively (separately measured in the *Scenario: Dimensions* view:
  WingsSpan ~3.7 m → ~0.7 m, BodyLength −67%, Alpha −55%) — that is the real payoff of
  geometry filtering, even though the *keypoint* 3D error only drops ~6% (keypoint error is
  dominated by centre/attitude, with span a secondary term).

- **Pose smoothing (Kalman q / poly window) barely affects the 3D keypoint error** on
  accepted frames (all `constant` rows sit at 2.549–2.563 m regardless of q). It mainly
  moves the **2D** error, and interacts with geometry:
  - For **2D**, the per-frame solve is near the noise floor, so the best you can do is a
    gentle *linear* trailing fit with `geometry=filter`: `poly w9d1 | filter` → 3.02 px
    (−8%), also the highest beats-noise (89%).
  - `geometry=constant` **raises 2D by ~0.5–0.8 px** (it pulls the wingtips off the
    per-frame 2D optimum), so there is a genuine 2D-vs-(3D+dimensions) trade-off.

- **Never use `per_frame` with an aggressive poly** (e.g. `poly w21d2 | per_frame` → 2D
  +43% worse): extrapolating noisy per-frame geometry amplifies it. `per_frame` only makes
  sense with light Kalman, and even then it gives nothing on 3D.

**Bottom line:**
- Want the best **3D / dimensions** → `geometry_mode = constant`; pose smoothing light
  (e.g. `poly w9 d1` or `kalman q≈0.3`). Accept ~+0.5 px on 2D.
- Want the best **2D** → `poly w9 d1`, `geometry_mode = filter`.
- One setting for both + dimensions → the **balanced** `poly w9d1 | constant`.

See `filter_sensitivity_pareto.png` (2D-vs-3D trade-off; lower-left is better) and
`filter_sensitivity_geom.png` (error vs smoothing strength, per geometry mode).

