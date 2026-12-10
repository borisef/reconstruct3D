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
                                   [--algo NAME] [--scenario DIR] [--outdir DIR]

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


# --------------------------------------------------------------------------- #
# Fixed scene constants (mirrors main_compare_algorithms.py)
# --------------------------------------------------------------------------- #
W, H = 1920, 1080
FOV_X_DEG = 5.0
BODY_LEN = 30.0       # L1 (m)
WING_SPAN = 40.0      # L2 (m)
RANGE_D = 2000.0      # nominal range to the body centre (m)

# Filter configurations compared (merged over trajectory_filter defaults).
DEFAULT_CONFIGS = [
    {"name": "kalman q=0.1", "method": "kalman",
     "process_noise_pos": 0.1, "process_noise_ang": 0.1},
    {"name": "kalman q=1",   "method": "kalman",
     "process_noise_pos": 1.0, "process_noise_ang": 1.0},
    {"name": "kalman q=10",  "method": "kalman",
     "process_noise_pos": 10.0, "process_noise_ang": 10.0},
    {"name": "poly w5 d2",   "method": "poly", "window_size": 5,
     "poly_degree": 2},
    {"name": "poly w9 d2",   "method": "poly", "window_size": 9,
     "poly_degree": 2},
    {"name": "poly w15 d2",  "method": "poly", "window_size": 15,
     "poly_degree": 2},
    {"name": "poly w7 d1",   "method": "poly", "window_size": 7,
     "poly_degree": 1},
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


def build_doc(cam, pts3d, V, D, sig_px, sig_vdeg, sig_range, rng):
    """A solver document (GT + Noisy_GT) for one frame."""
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
    _add_noise(doc, sig_px, sig_vdeg, sig_range, rng)
    return doc


def build_scenario_docs(cam, frames, sig_px, sig_vdeg, sig_range, dropout, rng,
                        algo_name):
    """Solve a whole synthetic scenario; mark dropped frames as rejected gaps.

    Returns (docs, dropped) where ``dropped`` is the set of frame indices with no
    Computed solution (randomly dropped, or a solve failure).
    """
    docs, dropped = [], set()
    for i, (pts, V, D) in enumerate(frames):
        d = build_doc(copy.deepcopy(cam), pts, V, D,
                      sig_px, sig_vdeg, sig_range, rng)
        drop = rng.random() < dropout
        if not drop:
            try:
                algo.solve_document(d, params={"input_noisy": True,
                                               "head_tail_solution": algo_name})
            except Exception:
                drop = True
        if drop:
            for k in aio.KEYPOINTS_3D:
                d["Coordinates_3D"][k]["Computed"] = None
            d["Rejection"] = {"reject": True, "hard_reasons": ["DROPPED"],
                              "reasons": ["DROPPED"]}
            dropped.add(i)
        docs.append(d)
    return docs, dropped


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
        algo_name, seed, scenario_dir=None, max_frames=0):
    """Accumulate before/after errors per configuration over ``trials`` runs.

    Returns (acc, frame_demo) where ``acc[name]`` holds lists of per-trial means
    (acc/gap 2D & 3D, before & after) and ``frame_demo`` is one trial's per-frame
    series for the error-vs-frame figure.
    """
    rng = np.random.default_rng(seed)
    cam = _camera()
    keys = ("acc2_b", "acc2_a", "acc3_b", "acc3_a", "gap2_a", "gap3_a")
    acc = {c["name"]: {k: [] for k in keys} for c in configs}
    before_acc = {"acc2": [], "acc3": []}
    frame_demo = None

    scn_frames = None
    if scenario_dir is not None:
        scn_frames = _load_scenario_frames(scenario_dir)
        if max_frames > 0:
            scn_frames = (scn_frames[0][:max_frames], scn_frames[1])

    for t in range(trials):
        if scn_frames is not None:
            frames, cam = scn_frames
        else:
            frames = synthetic_trajectory(rng, n_frames)
        if max_frames > 0:
            frames = frames[:max_frames]
        docs, dropped = build_scenario_docs(
            cam, frames, sig_px, sig_vdeg, sig_range, dropout, rng, algo_name)
        kept = np.array([i for i in range(len(docs)) if i not in dropped])
        gaps = np.array(sorted(dropped), dtype=int)
        if kept.size == 0:
            continue

        e2_b, e3_b = frame_error_series(docs, "Computed")
        before_acc["acc2"].append(np.nanmean(e2_b[kept]))
        before_acc["acc3"].append(np.nanmean(e3_b[kept]))

        best_name, best_e3 = None, np.inf
        per_cfg_after = {}
        for c in configs:
            tf.filter_scenario(docs, {k: v for k, v in c.items() if k != "name"})
            e2_a, e3_a = frame_error_series(docs, "Filtered")
            acc[c["name"]]["acc2_b"].append(np.nanmean(e2_b[kept]))
            acc[c["name"]]["acc2_a"].append(np.nanmean(e2_a[kept]))
            acc[c["name"]]["acc3_b"].append(np.nanmean(e3_b[kept]))
            acc[c["name"]]["acc3_a"].append(np.nanmean(e3_a[kept]))
            if gaps.size:
                acc[c["name"]]["gap2_a"].append(np.nanmean(e2_a[gaps]))
                acc[c["name"]]["gap3_a"].append(np.nanmean(e3_a[gaps]))
            per_cfg_after[c["name"]] = (e2_a.copy(), e3_a.copy())
            m = np.nanmean(e3_a[kept])
            if m < best_e3:
                best_name, best_e3 = c["name"], m

        if frame_demo is None:
            frame_demo = {"before": (e2_b, e3_b), "after": per_cfg_after,
                          "best": best_name, "dropped": gaps, "n": len(docs)}
    return acc, before_acc, frame_demo


def _load_scenario_frames(folder):
    """(frames, cam) from a real scenario folder (reuses the viewer loader)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "GUI"))
    from viewer import load_scenario, scenario_doc   # noqa: E402
    scn = load_scenario(folder)
    frames = []
    cam = None
    for i in range(scn["n"]):
        d = scenario_doc(scn, i)
        cam = d["Camera_parameters"]
        pts = [_xyz(d["Coordinates_3D"][k]["GT"]) for k in aio.KEYPOINTS_3D]
        v = d["Velocity_vector_3D"]["GT"]
        V = np.array([v["V_x"], v["V_y"], v["V_z"]]) if v else \
            (pts[1] - pts[0])
        D = d["Range_meters"]["GT"]
        D = float(D) if D is not None else float(np.linalg.norm(
            0.5 * (pts[0] + pts[1])))
        frames.append((pts, V, D))
    return frames, cam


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
        r = {"name": c["name"],
             "acc2_b": _stat(a["acc2_b"]), "acc2_a": _stat(a["acc2_a"]),
             "acc3_b": _stat(a["acc3_b"]), "acc3_a": _stat(a["acc3_a"]),
             "gap2_a": _stat(a["gap2_a"]), "gap3_a": _stat(a["gap3_a"])}
        r["impr2"] = _impr(r["acc2_b"], r["acc2_a"])
        r["impr3"] = _impr(r["acc3_b"], r["acc3_a"])
        rows.append(r)
    return rows


def print_report(rows, trials, sig_px, sig_vdeg, dropout):
    print(f"\nTrajectory-filter performance — {trials} trajectories; "
          f"noise 2D {sig_px:.1f} px, velocity {sig_vdeg:.1f}°, "
          f"dropout {dropout:.0%}.")
    print("Error = mean keypoint error vs GT. 'acc' = accepted frames "
          "(smoothing), 'gap' = dropped frames (prediction).\n")
    print(f"  {'config':<12} | {'2D before':>9} {'2D after':>9} {'Δ2D%':>6} "
          f"| {'3D before':>9} {'3D after':>9} {'Δ3D%':>6} "
          f"| {'gap 2D':>7} {'gap 3D':>7}")
    print("  " + "-" * 92)
    for r in rows:
        print(f"  {r['name']:<12} | {r['acc2_b']:9.2f} {r['acc2_a']:9.2f} "
              f"{r['impr2']:6.1f} | {r['acc3_b']:9.2f} {r['acc3_a']:9.2f} "
              f"{r['impr3']:6.1f} | {r['gap2_a']:7.2f} {r['gap3_a']:7.3f}")
    best = max((r for r in rows if np.isfinite(r["impr3"])),
               key=lambda r: r["impr3"], default=None)
    if best:
        print(f"\n  best 3D improvement: {best['name']} "
              f"({best['impr3']:.1f}% on accepted frames)\n")


def write_csv(rows, trials, sig_px, sig_vdeg, sig_range, dropout, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "trials", "noise_px", "noise_vdeg", "noise_range_m",
                    "dropout",
                    "acc_2d_before_px", "acc_2d_after_px", "improve_2d_pct",
                    "acc_3d_before_m", "acc_3d_after_m", "improve_3d_pct",
                    "gap_2d_after_px", "gap_3d_after_m"])
        for r in rows:
            w.writerow([r["name"], trials, sig_px, sig_vdeg, sig_range, dropout,
                        f"{r['acc2_b']:.4f}", f"{r['acc2_a']:.4f}",
                        f"{r['impr2']:.2f}", f"{r['acc3_b']:.4f}",
                        f"{r['acc3_a']:.4f}", f"{r['impr3']:.2f}",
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
    p.add_argument("--algo", default="#1",
                   help="head/tail solver used for the per-frame solve")
    p.add_argument("--scenario", default=None,
                   help="use a real scenario folder (e.g. inputs/TEST4) instead "
                        "of synthetic trajectories; --trials re-noises it")
    p.add_argument("--max-frames", type=int, default=0,
                   help="cap frames per trajectory (0 = no cap; useful for large "
                        "scenarios such as TEST4's 7121 frames)")
    p.add_argument("--outdir", default=os.path.join(here, "outputs"),
                   help="output directory")
    args = p.parse_args()

    acc, before_acc, demo = run(
        DEFAULT_CONFIGS, args.trials, args.frames, args.noise_px,
        args.noise_vdeg, args.noise_range, args.dropout, args.algo, args.seed,
        scenario_dir=args.scenario, max_frames=args.max_frames)
    rows = summarise(DEFAULT_CONFIGS, acc, before_acc)
    print_report(rows, args.trials, args.noise_px, args.noise_vdeg, args.dropout)
    write_csv(rows, args.trials, args.noise_px, args.noise_vdeg, args.noise_range,
              args.dropout, os.path.join(args.outdir, "filter_comparison.csv"))
    plot_bars(rows, os.path.join(args.outdir, "filter_comparison.png"))
    plot_frames(demo, os.path.join(args.outdir, "filter_comparison_frames.png"))


if __name__ == "__main__":
    main()
