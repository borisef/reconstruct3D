# Rejection parameters — reference and tuning guide

How the `"joint constrained"` solver decides to **reject** a frame, which
parameters control it, which direction to move each one to reject **less**, the
current **defaults**, and a **minimum-rejection preset**.

Applies only to `head_tail_solution = "joint constrained"` (paper Part III,
implemented in `docs/joint_solver.py`, driven from `main.py` / the GUI "Set Algo
Params" form). The other solutions never produce a rejection verdict.

---

## 1. What "reject" means

Each solved frame gets a verdict stored in `doc["Rejection"]`:
`reject` (bool), `reasons`, `hard_reasons`, `soft_reasons`, `usable`, plus
diagnostics. **`reject` is true iff at least one HARD reason fired.**

- **HARD reasons** → the solution is wrong or meaningless; the whole frame is
  rejected.
- **SOFT reasons** → the fit is sound but this view does not observe everything;
  the frame is **kept**, only the named outputs are flagged in `usable`.

> **The single most common confusion:** the **gates** (`gate_px`,
> `gate_angle_min_deg`, `gate_angle_max_deg`, `gate_sigma_alpha`) produce **only
> SOFT** flags. **They never reject a frame.** Tuning them does nothing to the
> reject rate — they only set the amber "usable" flags and the soft banner.

### The mnemonic

> **To reject LESS, make everything BIGGER / WIDER — except `p_value`, which you
> make SMALLER.**

---

## 2. HARD reasons and what triggers them

| Reason code | Fires when | Controlled by |
|---|---|---|
| `FIT_INCONSISTENT` | `2·cost > χ²(1 − p_value, dof)` | `p_value`, `sigma_px`, `sigma_V_deg`, `loss`, `f_scale` |
| `ILL_CONDITIONED` | `cond(J) > cond_max` | `cond_max` |
| `BOUND_ACTIVE` | a ratio / size bound is active (an alpha bound is the soft `ALPHA_AT_BOUND`) | `ratio_max`, `L1_min/max`, `L2_min/max` |
| `NONPHYSICAL` | `L1` or `L2` outside `plausible_L`, **or** `alpha ∉ [−0.01, 1.01]` | `plausible_L_min/max` (L1,L2 only; the alpha part is hardcoded) |
| `L2_RANGE_NOT_MET` | an `L2_range` was requested but not achieved | `L2_min`, `L2_max` (blank = off) |
| `UNDERDETERMINED` | `dof < 0` (fewer usable keypoints than unknowns) | — (structural) |
| `BODY_AXIS_FLIPPED` | fitted nose points opposite the velocity, `(R·e_y)·v̂ ≤ 0` | — (structural, tail/nose swap) |
| `SOLVER_FAILED` | no convergence / non-finite result | — (structural) |

SOFT reasons (never reject): `L1_UNOBSERVABLE`, `L2_UNOBSERVABLE`,
`ROLL_UNOBSERVABLE`, `ALPHA_UNOBSERVABLE`, `ALPHA_AT_BOUND` (alpha clamped at
`alpha_min/max`: alpha and L1 are flagged not usable, the rest is kept),
`NO_REDUNDANCY`.

---

## 3. Parameters that affect the reject rate

Direction = how to move the value to reject **less**.

| Parameter | Reason it controls | Reject less → | Intuition |
|---|---|---|---|
| **`p_value`** | `FIT_INCONSISTENT` | **smaller** (e.g. 1e-3 → 1e-6) | It is the false-alarm rate / significance level. Reject needs `2·cost > χ²(1−p, dof)`. Smaller `p` → higher threshold → more evidence required to reject. **This is the one that moves the "wrong" way.** |
| **`sigma_px`** | `FIT_INCONSISTENT` | **bigger** | Residuals are `error / sigma`. A bigger assumed keypoint noise shrinks the normalized cost, so good fits stop tripping the χ² test. Best practice: set it to the *real* keypoint noise. |
| **`sigma_V_deg`** | `FIT_INCONSISTENT` | **bigger** | Same, for the velocity-direction residual. Raise it when the velocity is noisy or the target crabs (velocity not exactly along the body). |
| **`loss`** | `FIT_INCONSISTENT` | `soft_l1` / `huber` | A robust loss down-weights a single bad keypoint so one outlier does not inflate the whole cost. |
| **`f_scale`** | `FIT_INCONSISTENT` | **smaller** | Soft threshold of the robust loss, in units of sigma; smaller robustifies sooner. |
| **`cond_max`** | `ILL_CONDITIONED` | **bigger** | Safety net on `cond(J)`; rarely the active cause. |
| **`ratio_max`** | `BOUND_ACTIVE` (ratio) | **bigger**, or blank = off | Bound is `1/k ≤ L1/L2 ≤ k`. Too tight clamps real shapes. Blank disables it entirely. |
| **`L1_min/max`, `L2_min/max`** | `BOUND_ACTIVE` (size), `L2_RANGE_NOT_MET` | **wider**, or blank = off | Absolute size boxes. Blank (default) = no size bound, so they cannot reject. |
| **`plausible_L_min/max`** | `NONPHYSICAL` (L1, L2) | **wider** | Sanity range for L1, L2. A solution outside it rejects. |
| **`alpha_min/max`** | `ALPHA_AT_BOUND` (soft) | see §5 caveat | `[0, 1]` is already the physical maximum; widening only swaps the reason to `NONPHYSICAL`. |

---

## 4. Default parameters (current)

From `DEFAULT_ALGO_PARAMS` in `main.py`. Only the rejection-relevant ones are
listed; `input_noisy`, `head_tail_solution`, `velocity_source` and the gates do
not affect the reject rate.

| Parameter | Default | Note |
|---|---|---|
| `sigma_px` | `1.0` | assumed keypoint noise [px] |
| `sigma_V_deg` | `1.0` | assumed velocity-direction noise [deg] |
| `ratio_max` | `6.0` | physical sanity bound `L1/L2 ∈ [1/6, 6]` (was 3.0 — too tight) |
| `alpha_min` / `alpha_max` | `0.0` / `1.0` | wing attachment point, physical range |
| `L1_min` / `L1_max` | `None` / `None` | absolute body-length box, off by default |
| `L2_min` / `L2_max` | `None` / `None` | absolute wingspan box, off by default |
| `loss` | `linear` | reprojection robust loss |
| `f_scale` | `3.0` | robust-loss soft threshold [sigma] |
| `p_value` | `1e-5` | χ² fit test; rejects only gross inconsistencies (was 1e-3) |
| `cond_max` | `1e7` | ill-conditioning safety net |
| `plausible_L_min` / `plausible_L_max` | `0.5` / `200.0` | NONPHYSICAL sanity range for L1, L2 [m] |

> The defaults were relaxed from the paper's test values (`ratio_max` 3 → 6,
> `p_value` 1e-3 → 1e-5) after they were found to reject good frames on real
> wide-wing data; see §7.

---

## 5. Why you cannot reach exactly 0 % by parameters

Three checks are **not parameter-controlled**:

1. **`alpha` physicality is hardcoded** as `−0.01 ≤ alpha ≤ 1.01`. On near nose-on
   views `alpha` is unobservable and drifts to a limit. Keep `alpha = [0, 1]` and
   it clamps → soft `ALPHA_AT_BOUND` (frame kept, alpha and L1 flagged not
   usable); widen `alpha` to avoid that and it drifts past `1.01` →
   `NONPHYSICAL` (rejected). **Keep `alpha = [0, 1]`.**
2. **`BODY_AXIS_FLIPPED`** — fitted nose points opposite the velocity (swapped
   tail/nose labels, or the solver settled on the wrong branch). A correctness
   check with no threshold.
3. **`SOLVER_FAILED`** — non-convergence / non-finite result.

So the parameter floor is the set of genuinely degenerate frames (α-unobservable
nose-on) plus label swaps — the frames you usually *want* flagged.

**For literal 0 %** a code change is needed: a `report_only` mode that computes
all the reasons but forces `reject = False`, keeping every frame while leaving the
reasons as warnings (banner and scenario overlay still show them). Not currently
implemented.

---

## 6. Minimum-rejection preset

Type these into "Set Algo Params"; everything else stays at default. This
disables every *tunable* hard reason.

| Field | Value | Disables |
|---|---|---|
| Reject chi2 p-value | **`1e-300`** | `FIT_INCONSISTENT` (threshold → ∞) |
| Reject cond(J) max | **`1e30`** | `ILL_CONDITIONED` |
| Max L1/L2 ratio k | **blank** | ratio `BOUND_ACTIVE` |
| L1 min / L1 max / L2 min / L2 max | **blank** | size `BOUND_ACTIVE`, `L2_RANGE_NOT_MET` |
| Plausible L min / max | **`0.001` / `100000`** | `NONPHYSICAL` for L1, L2 |
| alpha min / max | leave **`0` / `1`** | (widening only swaps the reason — see §5) |

Remaining after this preset: `BODY_AXIS_FLIPPED`, `SOLVER_FAILED`, and the
hardcoded `alpha` rejects — all structural.

---

## 7. Measured on TEST4

Same 509-frame sample (`inputs/TEST4`, every 14th frame, `input_noisy = True`):

| Parameter set | Reject rate | Remaining hard reasons |
|---|---|---|
| Paper-tight (`ratio_max = 3`, `p_value = 1e-3`) | **9.0 %** | `BOUND_ACTIVE` 27, `FIT_INCONSISTENT` 19, `BODY_AXIS_FLIPPED` 1 |
| Current defaults (`ratio_max = 6`, `p_value = 1e-5`) | **4.1 %** | `BOUND_ACTIVE` 16, `FIT_INCONSISTENT` 4, `BODY_AXIS_FLIPPED` 1 |
| Minimum-rejection preset (§6) | **2.55 %** | `NONPHYSICAL` 12, `BODY_AXIS_FLIPPED` 1 |

Note on this dataset: the rejected frames were **not** worse than the accepted
ones (mean 3D keypoint error ~7 m for both) — because at TEST4's long range the
absolute 3D error is dominated by depth geometry for every frame, accepted or
not. The reject verdict is about *fit trustworthiness* (consistency + bounds),
not absolute error magnitude. Use the scenario-results overlay (rejected frames
shaded red across the three error plots) to judge peak-vs-reject correlation
visually.

> **Update.** The figures above predate two fixes: the TEST4 range is now
> anchored to the wing midpoint it is measured to (`range_reference`; the ~7 m
> error was mostly that mismatch — on exact inputs it drops from 2.5 m to
> millimetres), and an alpha clamped at `alpha_min/max` is now the soft
> `ALPHA_AT_BOUND` instead of `BOUND_ACTIVE` (those frames keep an accurate
> rotation and range point; only alpha / L1 are flagged), so the `BOUND_ACTIVE`
> counts above now apply to size / ratio bounds only.
