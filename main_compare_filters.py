"""
main_compare_filters.py

Performance report for the temporal trajectory filter (``trajectory_filter``):
how much the per-frame 2D and 3D reconstruction errors improve AFTER filtering,
and how different filter parameters compare.

For each Monte-Carlo trial we

    1. build a smooth GT trajectory of an aircraft flying with (near) constant
       velocity + constant acceleration -- a gently curving path that stays in
       frame, with a smoothly rolling body (the regime the filter assumes),
    2. project the four keypoints per frame to pixels, derive the GT velocity
       (body axis) and range, and add Gaussian noise to the 2D keypoints and the
       velocity direction (range optional) -> the Noisy_GT the solver consumes,
    3. drop a fraction of frames at random (``--dropout``) to mimic the frames
       the real solver rejects, so the gap-filling is measured too,
    4. solve every (kept) frame with ``main.solve_document`` -> the *before*
       reconstruction (Computed),
    5. for every filter configuration run ``trajectory_filter.filter_scenario``
       -> the *after* reconstruction (Filtered), and
    6. measure, against GT,
           2D error = mean_i || project(est_i) - GT_px_i ||   (pixels)
           3D error = mean_i || GT_i - est_i ||               (metres)
       for the accepted frames (smoothing gain) and separately for the dropped
       frames (prediction / gap-fill quality).

The *before* numbers are identical across configurations (same solve), so every
configuration is scored as the error and the improvement over that one baseline.
Results are averaged over ``--trials`` trajectories.

Outputs (in outputs/):
    filter_comparison.csv          -- one row per filter configuration:
                                      before/after mean 2D & 3D error and the
                                      improvement %, on accepted and gap frames
    filter_comparison.png          -- grouped bars: 2D and 3D error before vs
                                      after, per configuration
    filter_comparison_frames.png   -- per-frame 2D & 3D error, before vs after,
                                      for the best 3D configuration (one trial),
                                      with the dropped frames shaded

Usage:
    python main_compare_filters.py [--trials N] [--frames M] [--seed S]
                                   [--noise-px PX] [--noise-vdeg DEG]
                                   [--noise-range M] [--dropout FRAC]
                                   [--algo NAME] [--scenario DIR] [--fix-flip]
                                   [--outdir DIR]

See also: trajectory_filter.py (the filter), main_compare_algorithms.py (the
sibling solver-accuracy report), main_GUI.py (interactive: Set Filter Params /
Filter All).
"""

import argparse
import copy
import csv
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")           # headless: we only save figures
import matplotlib.pyplot as plt  # noqa: E402

import aircraft_io as aio        # noqa: E402
import main as algo              # noqa: E402
import trajectory_filter as tf   # noqa: E402
import flip_fix as ff            # noqa: E402
import rigid_refit as rr         # noqa: E402


# --------------------------------------------------------------------------- #
# Fixed scene constants (mirrors main_compare_algorithms.py)
# --------------------------------------------------------------------------- #
W, H = 1920, 1080
FOV_X_DEG = 5.0
BODY_LEN = 30.0       # L1 (m)
WING_SPAN = 40.0      # L2 (m)
RANGE_D = 2000.0      # nominal range to the body centre (m)

# Filter configurations compared (merged over trajectory_filter defaults).
def _kal(q):
    return {"name": f"kalman q={q:g}", "method": "kalman",
            "process_noise_pos": q, "process_noise_ang": q}


def _poly(w, d):
    return {"name": f"poly w{w} d{d}", "method": "poly",
            "window_size": w, "poly_degree": d}


# A broad sweep: Kalman at a range of process-noise (smoothing strength) and
# polynomials at a range of window/degree. Kalman q small = heavy smoothing,
# large = tracks the measurement; poly wider window = heavier smoothing.
DEFAULT_CONFIGS = [
    _kal(0.01), _kal(0.1), _kal(0.5), _kal(1.0), _kal(5.0), _kal(20.0),
    _poly(5, 2), _poly(7, 2), _poly(9, 2), _poly(13, 2), _poly(21, 2),
    _poly(5, 1), _poly(9, 1), _poly(9, 3),
]


def _camera():
    fov_y = np.rad2deg(2.0 * np.arctan(np.tan(np.deg2rad(FOV_X_DEG) / 2.0) * H / W))
    return {"fov_X_deg": float(FOV_X_DEG), "fov_Y_deg": float(fov_y),
            "H_pixels": H, "W_pixels": W}


def _xyz(d):
    return None if d is None else np.array([d["X"], d["Y"], d["Z"]])


def _rot_about(axis, angle):
    """Rodrigues rotation matrix about ``axis`` (unit) by ``angle`` rad."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


# --------------------------------------------------------------------------- #
# Synthetic smooth trajectory
# --------------------------------------------------------------------------- #
def _keypoints(c, vel, roll, body_len=BODY_LEN, span=WING_SPAN):
    """Four GT keypoints for a body at centre ``c`` flying along ``vel`` with a
    given ``roll`` (wing midpoint at the body centre: the alpha = 0.5 regime)."""
    y = vel / np.linalg.norm(vel)                 # tail -> nose (body axis)
    ref = np.array([0.0, 1.0, 0.0])
    if abs(y @ ref) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    x0 = np.cross(ref, y)
    x0 = x0 / np.linalg.norm(x0)
    x = _rot_about(y, roll) @ x0                  # left -> right wing
    P1 = c - 0.5 * body_len * y
    P2 = c + 0.5 * body_len * y
    P3 = c - 0.5 * span * x
    P4 = c + 0.5 * span * x
    return [P1, P2, P3, P4]


def synthetic_trajectory(rng, n_frames):
    """A GT trajectory obeying the filter's motion model: list of
    (keypoints, velocity, range) per frame.

    The body centre follows an exact constant-velocity + constant-acceleration
    path  c(i) = c0 + v0 i + 1/2 a i^2  (a genuine degree-2 path, so a const-accel
    Kalman or a degree-2 polynomial can represent it exactly), with a near-forward
    heading so the body axis -- which the solver takes from the velocity -- is
    almost constant, and a linearly drifting roll (constant roll rate). Thus with
    no noise the filter reproduces the track; with noise it should denoise it.
    The in-frame envelope is enforced by scaling the motion down if needed.
    """
    tanx = np.tan(np.deg2rad(FOV_X_DEG) / 2.0)
    tany = tanx * H / W
    # Heading at a healthy view angle to the line of sight (~[0,0,1]); a nose-on
    # heading makes the single-frame reconstruction degenerate (see
    # main_compare_algorithms.VIEW_ANGLE_BAND), which would swamp any filtering.
    theta = np.deg2rad(rng.uniform(30.0, 55.0))         # body axis vs line of sight
    phi = rng.uniform(0.0, 2 * np.pi)
    b = np.array([np.sin(theta) * np.cos(phi),
                  np.sin(theta) * np.sin(phi), np.cos(theta)])
    speed = rng.uniform(0.5, 1.0)                       # m / frame
    v0 = speed * b
    a = rng.normal(0, 1, 3)
    a = a / np.linalg.norm(a) * rng.uniform(0.002, 0.008)   # small const accel
    roll0 = rng.uniform(-0.3, 0.3)
    roll_rate = np.deg2rad(rng.uniform(-0.6, 0.6))      # rad per frame (linear)

    def build_positions(v0, a):
        off = np.array([v0 * i + 0.5 * a * i * i for i in range(n_frames)])
        off -= off.mean(0)                              # centre the sweep on axis
        return np.array([0.0, 0.0, RANGE_D]) + off

    pos = build_positions(v0, a)
    worst = np.max(np.maximum(np.abs(pos[:, 0] / pos[:, 2]) / tanx,
                              np.abs(pos[:, 1] / pos[:, 2]) / tany))
    if worst > 0.85:                                    # keep every frame in frame
        s = 0.85 / worst
        v0, a = v0 * s, a * s
        pos = build_positions(v0, a)

    frames = []
    for i in range(n_frames):
        c = pos[i]
        vel = v0 + a * i                                # analytic velocity
        roll = roll0 + roll_rate * i
        pts = _keypoints(c, vel, roll)
        frames.append((pts, vel / np.linalg.norm(vel), float(np.linalg.norm(c))))
    return frames


# --------------------------------------------------------------------------- #
# Documents: GT + noisy measurements
# --------------------------------------------------------------------------- #
def _add_noise(doc, sig_px, sig_vdeg, sig_range, rng):
    """Fill Noisy_GT = GT + noise (2D Gaussian, velocity direction, range)."""
    for k in aio.KEYPOINTS_2D:
        e = doc["Coordinates_2D"][k]["GT"]
        gt = np.array([e["u"], e["v"]])
        n = gt + rng.normal(0.0, sig_px, 2) if sig_px else gt
        doc["Coordinates_2D"][k]["Noisy_GT"] = aio.vec2(n)
    e = doc["Velocity_vector_3D"]["GT"]
    V = np.array([e["V_x"], e["V_y"], e["V_z"]])
    mag = np.linalg.norm(V)
    Vn = V
    if mag > 1e-12 and sig_vdeg:
        u = V / mag
        axis = np.cross(u, rng.normal(0.0, 1.0, 3))
        na = np.linalg.norm(axis)
        if na > 1e-12:
            u = _rot_about(axis / na, np.deg2rad(rng.normal(0.0, sig_vdeg))) @ u
        Vn = u * mag
    doc["Velocity_vector_3D"]["Noisy_GT"] = aio.vel(Vn)
    D = doc["Range_meters"]["GT"]
    Dn = max(1.0, D + rng.normal(0.0, sig_range)) if sig_range else D
    doc["Range_meters"]["Noisy_GT"] = aio.scalar(Dn)


def build_doc(cam, pts3d, V, D, sig_px, sig_vdeg, sig_range, rng,
              range_reference=None):
    """A solver document (GT + Noisy_GT) for one frame.

    ``range_reference`` ("body_center" / "wing_center") records which point the
    range ``D`` is measured to; None leaves the solver default (body centre).
    """
    fx, fy, cx, cy = aio.camera_intrinsics(cam)
    px = [aio.project_pixel(P, fx, fy, cx, cy) for P in pts3d]
    doc = {
        "Camera_parameters": cam,
        "Coordinates_3D": {
            name: aio.variant_block(variants=aio.VARIANTS_3D, GT=aio.vec3(P))
            for name, P in zip(aio.KEYPOINTS_3D, pts3d)},
        "Coordinates_2D": {
            name: aio.variant_block(GT=aio.vec2(p))
            for name, p in zip(aio.KEYPOINTS_2D, px)},
        "Velocity_vector_3D": aio.variant_block(GT=aio.vel(V)),
        "Range_meters": aio.variant_block(GT=aio.scalar(D)),
    }
    if range_reference is not None:
        doc["Range_reference"] = range_reference
    _add_noise(doc, sig_px, sig_vdeg, sig_range, rng)
    return doc


def build_scenario_docs(cam, frames, sig_px, sig_vdeg, sig_range, dropout, rng,
                        algo_name, weights=None, range_reference=None,
                        times=None, fix_flip=False, rigid_refit=False,
                        refit_history=0):
    """Solve a whole synthetic scenario; mark dropped/rejected frames as gaps.

    Each frame is solved with ``algo_name`` (and ``weights`` when given, e.g. the
    "joint constrained" solver with confidence weights). A frame becomes a gap --
    no Computed solution -- when it is randomly dropped (``dropout``), the solve
    fails, or the "joint constrained" verdict rejects it. ``times`` (optional,
    seconds per frame) is stored as each doc's ``Time_stamp`` for the filter.
    ``fix_flip`` then runs the per-frame FixFlip step (``flip_fix``) over the
    solved frames, as the GUI's Fix Flip button does before Filter All, and
    ``rigid_refit`` the Rigid Refit step (``rigid_refit``: every solved
    frame's pose re-fitted with a fixed size, the causal median over the last
    ``refit_history`` frames, 0 = all so far), as the GUI's Rigid Refit
    button does after Fix Flip.
    Returns (docs, dropped).
    """
    docs, dropped = [], set()
    params = {"input_noisy": True, "head_tail_solution": algo_name}
    for i, (pts, V, D) in enumerate(frames):
        d = build_doc(copy.deepcopy(cam), pts, V, D,
                      sig_px, sig_vdeg, sig_range, rng,
                      range_reference=range_reference)
        if times is not None and times[i] is not None:
            d["Time_stamp"] = float(times[i])
        drop = rng.random() < dropout
        if not drop:
            try:
                algo.solve_document(d, params=params, weights=weights)
                if (d.get("Rejection") or {}).get("reject"):
                    drop = True             # solver's own reject verdict -> gap
            except Exception:
                drop = True
        if drop:
            for k in aio.KEYPOINTS_3D:
                d["Coordinates_3D"][k]["Computed"] = None
            if not (d.get("Rejection") or {}).get("reject"):
                d["Rejection"] = {"reject": True, "hard_reasons": ["DROPPED"],
                                  "reasons": ["DROPPED"]}
            dropped.add(i)
        docs.append(d)
    if fix_flip:
        ff.fix_flips(docs)
    if rigid_refit:
        rr.refit_scenario(docs, params={"history_frames": refit_history})
    return docs, dropped


def noisy_baseline_2d(docs):
    """Per-frame mean pixel error of the Noisy_GT keypoints vs GT (the baseline
    the filtered reprojection is compared against)."""
    n = len(docs)
    e2n = np.full(n, np.nan)
    for i, d in enumerate(docs):
        errs = []
        for k in aio.KEYPOINTS_2D:
            g = d["Coordinates_2D"][k]["GT"]
            ny = d["Coordinates_2D"][k].get("Noisy_GT")
            if g is not None and ny is not None:
                errs.append(np.linalg.norm(np.array([ny["u"], ny["v"]])
                                           - np.array([g["u"], g["v"]])))
        if errs:
            e2n[i] = float(np.mean(errs))
    return e2n


# --------------------------------------------------------------------------- #
# Errors vs GT
# --------------------------------------------------------------------------- #
def _errors(gt3d, est3d, gt2d_px, fx, fy, cx, cy):
    """(mean 2D px, mean 3D m) of an estimate vs GT, or (nan, nan)."""
    if est3d is None or any(P is None for P in est3d):
        return np.nan, np.nan
    e3 = np.mean([np.linalg.norm(g - e) for g, e in zip(gt3d, est3d)])
    e2 = []
    for e, gpx in zip(est3d, gt2d_px):
        if e[2] > 1e-9:
            e2.append(np.linalg.norm(aio.project_pixel(e, fx, fy, cx, cy) - gpx))
    e2 = np.mean(e2) if e2 else np.nan
    return float(e2), float(e3)


def frame_error_series(docs, est_source):
    """Per-frame (e2d_px, e3d_m) arrays for an estimate source over all frames.

    ``est_source`` is "Computed" (the raw solve) or "Filtered" (reads the
    ``doc["Filtered"]`` block written by trajectory_filter). NaN where the source
    has no estimate for that frame.
    """
    n = len(docs)
    e2 = np.full(n, np.nan)
    e3 = np.full(n, np.nan)
    for i, d in enumerate(docs):
        fx, fy, cx, cy = aio.camera_intrinsics(d["Camera_parameters"])
        gt3d = [_xyz(d["Coordinates_3D"][k]["GT"]) for k in aio.KEYPOINTS_3D]
        gt2d = []
        for k in aio.KEYPOINTS_2D:
            g = d["Coordinates_2D"][k]["GT"]
            gt2d.append(np.array([g["u"], g["v"]]))
        if est_source == "Computed":
            est = [_xyz(d["Coordinates_3D"][k].get("Computed"))
                   for k in aio.KEYPOINTS_3D]
        else:
            fb = d.get("Filtered")
            est = None if fb is None else \
                [np.asarray(fb["coords_3d"][k], float) for k in aio.KEYPOINTS_3D]
        e2[i], e3[i] = _errors(gt3d, est, gt2d, fx, fy, cx, cy)
    return e2, e3


# --------------------------------------------------------------------------- #
# Monte-Carlo run
# --------------------------------------------------------------------------- #
def run(configs, trials, n_frames, sig_px, sig_vdeg, sig_range, dropout,
        algo_name, seed, scenario_dir=None, max_frames=0, weights=None,
        fix_flip=False, rigid_refit=False, refit_history=0):
    """Accumulate before/after errors per configuration over ``trials`` runs.

    ``acc[name]`` collects per-trial means (acc/gap 2D & 3D, before & after) plus
    the per-trial "beats the noisy baseline" counts (``bn_filt``, ``bn_comp``) and
    the accepted-frame count (``n_acc``). ``before_acc`` holds the common baseline
    and ``frame_demo`` one trial's per-frame series for the error-vs-frame figure.
    """
    rng = np.random.default_rng(seed)
    cam = _camera()
    keys = ("acc2_b", "acc2_a", "acc3_b", "acc3_a", "gap2_a", "gap3_a",
            "bn_filt", "bn_comp", "n_acc", "bn_all", "n_all")
    acc = {c["name"]: {k: [] for k in keys} for c in configs}
    before_acc = {"acc2": [], "acc3": [], "bn_comp": [], "n_acc": []}
    frame_demo = None

    scn_frames = None
    scn_ref = scn_times = None
    if scenario_dir is not None:
        frames_all, cam_scn, scn_ref, scn_times = \
            _load_scenario_frames(scenario_dir)
        if max_frames > 0:
            frames_all = frames_all[:max_frames]
            scn_times = scn_times[:max_frames] if scn_times else scn_times
        scn_frames = (frames_all, cam_scn)

    for t in range(trials):
        if scn_frames is not None:
            frames, cam = scn_frames
        else:
            frames = synthetic_trajectory(rng, n_frames)
        if max_frames > 0:
            frames = frames[:max_frames]
        docs, dropped = build_scenario_docs(
            cam, frames, sig_px, sig_vdeg, sig_range, dropout, rng, algo_name,
            weights=weights,
            range_reference=scn_ref if scn_frames is not None else None,
            times=scn_times if scn_frames is not None else None,
            fix_flip=fix_flip, rigid_refit=rigid_refit,
            refit_history=refit_history)
        kept = np.array([i for i in range(len(docs)) if i not in dropped])
        gaps = np.array(sorted(dropped), dtype=int)
        if kept.size == 0:
            continue

        e2n = noisy_baseline_2d(docs)                 # noisy-vs-GT 2D baseline
        e2_b, e3_b = frame_error_series(docs, "Computed")
        before_acc["acc2"].append(np.nanmean(e2_b[kept]))
        before_acc["acc3"].append(np.nanmean(e3_b[kept]))
        before_acc["bn_comp"].append(int(np.sum(e2_b[kept] < e2n[kept])))
        before_acc["n_acc"].append(int(kept.size))

        best_name, best_e3 = None, np.inf
        per_cfg_after = {}
        for c in configs:
            tf.filter_scenario(docs, {k: v for k, v in c.items() if k != "name"})
            e2_a, e3_a = frame_error_series(docs, "Filtered")
            a = acc[c["name"]]
            a["acc2_b"].append(np.nanmean(e2_b[kept]))
            a["acc2_a"].append(np.nanmean(e2_a[kept]))
            a["acc3_b"].append(np.nanmean(e3_b[kept]))
            a["acc3_a"].append(np.nanmean(e3_a[kept]))
            # "filtered beats noisy": filtered reprojection error below the noisy
            # baseline. Counted over ALL frames with a filtered estimate (incl.
            # the filled rejected frames -- where the raw pipeline has nothing)
            # as the headline, and over accepted frames for the GUI-matching view.
            valid = np.isfinite(e2_a) & np.isfinite(e2n)
            a["bn_all"].append(int(np.sum(e2_a[valid] < e2n[valid])))
            a["n_all"].append(int(valid.sum()))
            a["bn_filt"].append(int(np.sum(e2_a[kept] < e2n[kept])))
            a["bn_comp"].append(int(np.sum(e2_b[kept] < e2n[kept])))
            a["n_acc"].append(int(kept.size))
            if gaps.size:
                a["gap2_a"].append(np.nanmean(e2_a[gaps]))
                a["gap3_a"].append(np.nanmean(e3_a[gaps]))
            per_cfg_after[c["name"]] = (e2_a.copy(), e3_a.copy())
            m = np.nanmean(e3_a[kept])
            if m < best_e3:
                best_name, best_e3 = c["name"], m

        if frame_demo is None:
            frame_demo = {"before": (e2_b, e3_b), "after": per_cfg_after,
                          "best": best_name, "dropped": gaps, "n": len(docs)}
    return acc, before_acc, frame_demo


def _load_scenario_frames(folder):
    """(frames, cam, range_reference, times) from a real scenario folder
    (reuses the viewer loader). ``range_reference`` is the point the metadata
    range is measured to (TEST4: the wing midpoint), or None for the default;
    ``times`` the per-frame time stamps [s] (None without a trajectory file)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "GUI"))
    from viewer import load_scenario, scenario_doc   # noqa: E402
    scn = load_scenario(folder)
    frames = []
    cam = None
    ref = None
    for i in range(scn["n"]):
        d = scenario_doc(scn, i)
        cam = d["Camera_parameters"]
        ref = ref or d.get("Range_reference")
        pts = [_xyz(d["Coordinates_3D"][k]["GT"]) for k in aio.KEYPOINTS_3D]
        v = d["Velocity_vector_3D"]["GT"]
        V = np.array([v["V_x"], v["V_y"], v["V_z"]]) if v else \
            (pts[1] - pts[0])
        D = d["Range_meters"]["GT"]
        if D is None:                   # range to the declared reference point
            a, b = (2, 3) if d.get("Range_reference") == "wing_center" \
                else (0, 1)
            D = np.linalg.norm(0.5 * (pts[a] + pts[b]))
        D = float(D)
        frames.append((pts, V, D))
    return frames, cam, ref, scn.get("times")


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _stat(vals):
    vals = [v for v in vals if np.isfinite(v)]
    return (float(np.mean(vals)) if vals else np.nan)


def _impr(before, after, eps=1e-4):
    # Below eps the baseline error is numerically zero (e.g. the noiseless
    # sanity run): an improvement percentage is meaningless, so report nan.
    return np.nan if not (np.isfinite(before) and before > eps and
                          np.isfinite(after)) else 100.0 * (before - after) / before


def summarise(configs, acc, before_acc):
    """One summary dict per configuration (means over trials)."""
    rows = []
    for c in configs:
        a = acc[c["name"]]
        n_acc = sum(a["n_acc"])
        n_all = sum(a["n_all"])
        r = {"name": c["name"],
             "acc2_b": _stat(a["acc2_b"]), "acc2_a": _stat(a["acc2_a"]),
             "acc3_b": _stat(a["acc3_b"]), "acc3_a": _stat(a["acc3_a"]),
             "gap2_a": _stat(a["gap2_a"]), "gap3_a": _stat(a["gap3_a"]),
             "n_acc": n_acc, "n_all": n_all,
             "bn_filt": sum(a["bn_filt"]), "bn_comp": sum(a["bn_comp"]),
             "bn_all": sum(a["bn_all"])}
        r["bn_all_pct"] = 100.0 * r["bn_all"] / n_all if n_all else np.nan
        r["bn_filt_pct"] = 100.0 * r["bn_filt"] / n_acc if n_acc else np.nan
        r["bn_comp_pct"] = 100.0 * r["bn_comp"] / n_acc if n_acc else np.nan
        r["impr2"] = _impr(r["acc2_b"], r["acc2_a"])
        r["impr3"] = _impr(r["acc3_b"], r["acc3_a"])
        rows.append(r)
    return rows


def print_report(rows, trials, sig_px, sig_vdeg, dropout):
    print(f"\nTrajectory-filter performance — {trials} trajectories; "
          f"noise 2D {sig_px:.1f} px, velocity {sig_vdeg:.1f}°, "
          f"dropout {dropout:.0%}.")
    print("Error = mean keypoint error vs GT. 'beatN' = ALL frames (incl. filled "
          "gaps) whose filtered 2D error < the noisy baseline.\n")
    print(f"  {'config':<12} | {'2D aft':>7} {'Δ2D%':>6} | {'3D aft':>7} "
          f"{'Δ3D%':>6} | {'beatN%':>7} {'beatN#':>8} | {'gap3D':>7}")
    print("  " + "-" * 78)
    for r in rows:
        print(f"  {r['name']:<12} | {r['acc2_a']:7.2f} {r['impr2']:6.1f} | "
              f"{r['acc3_a']:7.2f} {r['impr3']:6.1f} | {r['bn_all_pct']:7.1f} "
              f"{r['bn_all']:8d} | {r['gap3_a']:7.3f}")
    if rows:
        bn0 = rows[0]
        print(f"\n  baseline: Computed (no filter) beats noise on "
              f"{bn0['bn_comp']}/{bn0['n_acc']} = {bn0['bn_comp_pct']:.1f}% "
              f"of accepted frames; 3D before = {bn0['acc3_b']:.3f} m "
              f"({bn0['n_all'] - bn0['n_acc']} gap frames the raw pipeline "
              f"leaves empty).")
    best_bn = max((r for r in rows if np.isfinite(r["bn_all_pct"])),
                  key=lambda r: r["bn_all"], default=None)
    best_3d = min((r for r in rows if np.isfinite(r["acc3_a"])),
                  key=lambda r: r["acc3_a"], default=None)
    if best_bn:
        print(f"  (1) max filtered-beats-noise: {best_bn['name']} "
              f"({best_bn['bn_all_pct']:.1f}%, {best_bn['bn_all']} frames)")
    if best_3d:
        print(f"  (2) min mean 3D error:        {best_3d['name']} "
              f"({best_3d['acc3_a']:.3f} m, Δ{best_3d['impr3']:.1f}%)\n")


def write_csv(rows, trials, sig_px, sig_vdeg, sig_range, dropout, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "trials", "noise_px", "noise_vdeg", "noise_range_m",
                    "dropout", "accepted_frames",
                    "acc_2d_before_px", "acc_2d_after_px", "improve_2d_pct",
                    "acc_3d_before_m", "acc_3d_after_m", "improve_3d_pct",
                    "all_frames", "filt_beats_noise_all",
                    "filt_beats_noise_all_pct",
                    "filt_beats_noise_acc", "comp_beats_noise_acc",
                    "gap_2d_after_px", "gap_3d_after_m"])
        for r in rows:
            w.writerow([r["name"], trials, sig_px, sig_vdeg, sig_range, dropout,
                        r["n_acc"],
                        f"{r['acc2_b']:.4f}", f"{r['acc2_a']:.4f}",
                        f"{r['impr2']:.2f}", f"{r['acc3_b']:.4f}",
                        f"{r['acc3_a']:.4f}", f"{r['impr3']:.2f}",
                        r["n_all"], r["bn_all"], f"{r['bn_all_pct']:.2f}",
                        r["bn_filt"], r["bn_comp"],
                        f"{r['gap2_a']:.4f}", f"{r['gap3_a']:.4f}"])
    print(f"Wrote {path}")


def plot_bars(rows, path):
    names = [r["name"] for r in rows]
    x = np.arange(len(names))
    fig, (ax2, ax3) = plt.subplots(1, 2, figsize=(13, 5))
    for ax, b, a, title, unit in (
            (ax2, "acc2_b", "acc2_a", "2D reprojection error", "px"),
            (ax3, "acc3_b", "acc3_a", "3D keypoint error", "m")):
        bvals = [r[b] for r in rows]
        avals = [r[a] for r in rows]
        ax.bar(x - 0.2, bvals, 0.4, label="before (Computed)", color="#1f77b4")
        ax.bar(x + 0.2, avals, 0.4, label="after (Filtered)", color="#17becf")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(f"mean error ({unit})")
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)
        ax.legend(fontsize=8)
    fig.suptitle("Trajectory filtering: error before vs after (accepted frames)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_frames(demo, path):
    if demo is None:
        return
    e2_b, e3_b = demo["before"]
    e2_a, e3_a = demo["after"][demo["best"]]
    frames = np.arange(demo["n"])
    fig, (ax2, ax3) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, eb, ea, unit, title in (
            (ax2, e2_b, e2_a, "px", "2D reprojection error (px)"),
            (ax3, e3_b, e3_a, "m", "3D keypoint error (m)")):
        ax.plot(frames, eb, color="#1f77b4", lw=1.5, label="before (Computed)")
        ax.plot(frames, ea, color="#17becf", lw=1.6, ls="--",
                label=f"after ({demo['best']})")
        for g in demo["dropped"]:
            ax.axvspan(g - 0.5, g + 0.5, color="#d62728", alpha=0.12)
        if demo["dropped"].size:
            ax.plot(demo["dropped"], ea[demo["dropped"]], "o", ms=5,
                    mfc="none", mec="#17becf", mew=1.4,
                    label="filled (dropped frame)")
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8, loc="upper right")
    ax3.set_xlabel("frame")
    fig.suptitle("Per-frame error before vs after filtering "
                 "(shaded = dropped/rejected frames filled by prediction)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=20,
                   help="Monte-Carlo trajectories to average over")
    p.add_argument("--frames", type=int, default=80,
                   help="frames per synthetic trajectory")
    p.add_argument("--seed", type=int, default=0, help="RNG seed")
    p.add_argument("--noise-px", type=float, default=10.0,
                   help="2D keypoint noise (pixels)")
    p.add_argument("--noise-vdeg", type=float, default=1.5,
                   help="velocity-direction noise (degrees)")
    p.add_argument("--noise-range", type=float, default=20.0,
                   help="range noise (metres)")
    p.add_argument("--dropout", type=float, default=0.1,
                   help="fraction of frames dropped (simulated rejections)")
    p.add_argument("--algo", default=None,
                   help="head/tail solver used for the per-frame solve (e.g. "
                        "'#1', 'Joint with wings', 'joint constrained'); "
                        "defaults to 'joint constrained' with --weights, else '#1'")
    p.add_argument("--weights", type=float, nargs=2, metavar=("MIN", "MAX"),
                   default=None,
                   help="enable 'joint constrained' confidence weights in "
                        "[MIN, MAX] (e.g. --weights 0.5 1.0); forces --algo "
                        "'joint constrained' unless --algo is given")
    p.add_argument("--scenario", default=None,
                   help="use a real scenario folder (e.g. inputs/TEST4) instead "
                        "of synthetic trajectories; --trials re-noises it")
    p.add_argument("--max-frames", type=int, default=0,
                   help="cap frames per trajectory (0 = no cap; useful for large "
                        "scenarios such as TEST4's 7121 frames)")
    p.add_argument("--fix-flip", action="store_true",
                   help="run the per-frame FixFlip step (flip_fix.py) on the "
                        "solved frames before filtering, like the GUI's Fix "
                        "Flip button (the 'before' numbers include it)")
    p.add_argument("--rigid-refit", action="store_true",
                   help="run the multi-frame Rigid Refit step (rigid_refit.py: "
                        "poses re-fitted with a fixed causal size) after "
                        "--fix-flip and before filtering, like the GUI's Rigid "
                        "Refit button (the 'before' numbers include it)")
    p.add_argument("--refit-history", type=int, default=0, metavar="N",
                   help="Rigid Refit size window: median over the last N "
                        "frames (0 = all frames so far; default 0)")
    p.add_argument("--outdir", default=os.path.join(here, "outputs"),
                   help="output directory")
    args = p.parse_args()

    weights = None
    if args.weights is not None:
        weights = {"disable_weights": False, "min_weight": args.weights[0],
                   "max_weight": args.weights[1]}
    algo_name = args.algo or ("joint constrained" if weights else "#1")
    print(f"Solver: {algo_name!r}"
          + (f", weights [{args.weights[0]:g}, {args.weights[1]:g}]"
             if weights else ""))

    acc, before_acc, demo = run(
        DEFAULT_CONFIGS, args.trials, args.frames, args.noise_px,
        args.noise_vdeg, args.noise_range, args.dropout, algo_name, args.seed,
        scenario_dir=args.scenario, max_frames=args.max_frames, weights=weights,
        fix_flip=args.fix_flip, rigid_refit=args.rigid_refit,
        refit_history=args.refit_history)
    rows = summarise(DEFAULT_CONFIGS, acc, before_acc)
    print_report(rows, args.trials, args.noise_px, args.noise_vdeg, args.dropout)
    write_csv(rows, args.trials, args.noise_px, args.noise_vdeg, args.noise_range,
              args.dropout, os.path.join(args.outdir, "filter_comparison.csv"))
    plot_bars(rows, os.path.join(args.outdir, "filter_comparison.png"))
    plot_frames(demo, os.path.join(args.outdir, "filter_comparison_frames.png"))


if __name__ == "__main__":
    main()
