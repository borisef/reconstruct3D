# Plan: `corrected_by2D_velocity` — fixing a noisy velocity with clean 2D

Status: **implemented** (2026-11-18). Exposed as the `velocity_source` algorithm
parameter (`vel_vec` / `corrected_by_2D_vel_vec`); composes with every head/tail
solution. The correction lives in `reconstruction_utils.correct_velocity_with_2d`
and is wired into `main.solve_document`; the GUI adds a "Velocity" dropdown and
draws the corrected vector dotted. Remaining follow-up: add it as a benchmark
condition in `main_compare_algorithms.py` (see "Verification idea" below).

## Revision — perspective-exact geometry and noise-weighted fusion

The formula below is the original **orthographic** version. Two problems:

1. It rotates about the optical axis, assuming the image of the body direction is
   `(Vx, Vy)`. Under perspective the image direction at `(u, v)` is
   `(Vx − u·Vz, Vy − v·Vz)`, so on **exact** data it adds 0.53° mean (1.5° p95)
   error for targets up to 2.5° off-axis.
2. It always replaces the azimuth, even when the 2D axis is noisier than the
   velocity: at 3 px / 1° (TEST4-like, fx ≈ 58 671 px) the error doubled
   (0.80° → 1.65° mean). Its `eps = 1e-12` gate never fires in normalized units.

Current `ru.correct_velocity_with_2d(V, uv_tail, uv_nose, sigma_uv, sigma_v)`:

- The body lies in the **interpretation plane** through the camera centre and
  the rays `d1 = (u1, v1, 1)`, `d2 = (u2, v2, 1)` (normal `n = d1 × d2`).
  Decompose `V` in `(t, n, m)`: `m` = line of sight (ray bisector), `t` = in-plane
  ⟂ `m`, oriented tail→nose. Keep the depth tilt `V·m`; the rest, length `r`,
  has azimuth `δ = atan2(V·n, V·t)` about `m`, which 2D measures as 0.
- Inverse-variance fusion: `δ' = w·δ`, `w = var2D / (var2D + varV)`,
  `var2D = (√2·σ_uv / |d2 − d1|)²`, `varV = (σ_v·|V| / r)²`. `σ_uv = 0` (or None)
  → plain replacement; `|V|` preserved.
- `main.corrected_velocity(doc, source, params)` takes `σ_uv = sigma_px / fx`
  and `σ_v = sigma_V_deg` from the algorithm parameters (the same noise model as
  the joint solvers).

Monte-Carlo (`b` random, D 2.6–6.2 km, target ≤0.3° off-axis, 4000 trials,
mean angle error to the true body axis):

| σ_px / σ_V | raw V | replace (exact plane) | fused |
|---|---|---|---|
| 0 / 3° | 2.43° | 1.55° | 1.55° |
| 1 / 3° | 2.40° | 1.71° | 1.70° |
| 3 / 3° | 2.37° | 2.40° | **2.14°** |
| 3 / 1° | 0.80° | 1.65° | 0.82° |
| 0.5 / 0.5° | 0.41° | 0.41° | **0.37°** |

The sections below describe the original design and are kept for history.

## Idea
The velocity vector points tail→nose, along the body axis, so its projection
onto the image is exactly the 2D tail→nose direction `p2 − p1`. When the 2D
keypoints are good but the velocity is noisy, the **in-plane azimuth** of the
velocity is far better known from 2D than from the velocity itself. The only
piece 2D cannot supply is the **out-of-plane tilt** (foreshortening toward/away
from the camera), which must still come from the noisy velocity.

So: decompose the noisy velocity in the camera frame, keep the perpendicular
(depth) component, and replace the in-plane direction with the accurate 2D
tail→nose direction.

## Geometry / formula
Camera at origin, optical axis +Z, image plane ⟂ Z. Noisy velocity in camera
coordinates `V = (Vx, Vy, Vz)`:

- in-plane (parallel to image): `(Vx, Vy, 0)`
- perpendicular (optical axis): `(0, 0, Vz)`

Correction:
1. Keep `Vz` (out-of-plane) and in-plane magnitude `s = hypot(Vx, Vy)`.
2. In-plane unit direction from 2D: `a = (du, dv, 0) / ‖(du, dv)‖`, where
   `(du, dv) = p2_norm − p1_norm` is the **labelled tail→nose** step in
   normalized image coords (nose P2 minus tail P1). Oriented, so no 180°
   ambiguity.
3. `corrected_by2D_velocity = normalize( s·a + (0, 0, Vz) )`.

Spherically, with `V = (sinθ cosφ, sinθ sinφ, cosθ)`: take **azimuth φ from 2D**,
**tilt θ from the noisy velocity**.

## Why it holds here
At ~2 km range with a narrow FOV the projection is near-orthographic, so
`p2 − p1` is an essentially exact readout of the in-plane velocity azimuth.
Expected to help most in the low-2D-noise / high-velocity-noise regime — the
`sigma_px = 0, sigma_vdeg = 5/10` rows of `outputs/algorithm_comparison.csv`.

## Edge cases / cautions
- **Sign**: use the oriented tail→nose vector `p2 − p1` (labels fix the sign).
- **Nose-on degeneracy**: when the body points near the optical axis both
  `s → 0` and `p2 − p1 → 0`; azimuth is ill-defined. Guard: if either magnitude
  is below a small epsilon, fall back to the raw velocity (do nothing).
- Direction only matters downstream (solvers normalize), so the final
  normalization is what's used; `s` only sets the in-plane/out-of-plane split.

## Integration (as built)
Chosen approach: a **velocity-preprocessing step before any solver**, selected by
the `velocity_source` algorithm parameter, so it composes with `#1` / `#2` /
`Average` / `Joint with wings` rather than being its own variant.

- `reconstruction_utils.correct_velocity_with_2d` — originally `(V, du, dv)`
  with the geometry above; now `(V, uv_tail, uv_nose, sigma_uv, sigma_v)`, see
  the revision at the top. Returns `V` unchanged in the degenerate cases.
- `main.solve_document` reads `doc["Velocity_vector_3D"][source]`, computes the
  corrected vector right after, **always** stores it in the `Computed` velocity
  slot (so the viewer can overlay it), and feeds it to the solvers only when
  `velocity_source == "corrected_by_2D_vel_vec"`.
- `main.DEFAULT_ALGO_PARAMS` gains `"velocity_source": "vel_vec"`; valid values in
  `main.VELOCITY_OPTIONS`; validated in `algo_params`.
- GUI: "Set Algo Params" grows a "Velocity" dropdown (persisted via prefs like
  the other params); the corrected velocity is drawn in the same green as the
  other velocity arrows but **dotted** (it is the `Computed` velocity variant),
  in the 2D view and both pinhole-scheme views.
- Benchmark follow-up (not yet done): add it as a condition in
  `main_compare_algorithms.py` and compare at the low-2D / high-velocity cells.

## Verification idea
In the Monte-Carlo benchmark, at `sigma_px ∈ {0, 5}` and
`sigma_vdeg ∈ {5, 10}`, the corrected velocity should markedly reduce `Err`
(especially rotation-driven error) versus the raw noisy velocity, while leaving
the low-velocity-noise cells essentially unchanged.
