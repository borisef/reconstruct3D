"""
main_compare_algorithms.py

Monte-Carlo accuracy comparison of three reconstruction algorithms exposed by
the GUI's "Head/Tail solution" parameter:

    #1               -- body solution 1 (direction first) + wings solver
    #2               -- body solution 2 (range first)      + wings solver
    Joint with wings -- single joint least-squares fit of all four keypoints

For each sample we

    1. sample a random aircraft pose/position (random orientation, random image
       position, view angle kept out of the degenerate nose-on / broadside
       bands) with a given wing-attachment point alpha (0 = tail .. 1 = nose),
    2. project its four keypoints to pixels and derive the GT velocity + range,
    3. add Gaussian noise to the 2D keypoints and to the velocity direction at a
       chosen level (the range is left exact -- the request varies 2D and
       velocity only),
    4. solve the SAME noisy document with each algorithm
       (``main.solve_document``), and
    5. measure the per-sample 3D error
           Err = mean_i || GT_i - Computed_i ||       (i = 1..4 keypoints, m)

Running the algorithms on identical noisy data per sample makes the comparison
paired. The run sweeps a grid of alpha values and (2D, velocity) noise levels.

Outputs (in outputs/):
    algorithm_comparison.csv       -- one row per setting (alpha, 2D, velocity):
                                      mean(Err) and std(Err) per algorithm
    algorithm_comparison_hist.png  -- one image: Err distribution per algorithm
                                      (rows = alpha) at one representative noise
                                      level

Usage:
    python main_compare_algorithms.py [--trials N] [--seed S]
                                      [--hist-noise PX DEG] [--outdir DIR]

See also: main.py (solver library + solve CLI), main_GUI.py (interactive GUI).
"""

import argparse
import copy
import csv
import os

import numpy as np
from scipy.spatial.transform import Rotation

import matplotlib
matplotlib.use("Agg")           # headless: we only save figures
import matplotlib.pyplot as plt  # noqa: E402

import aircraft_io as aio        # noqa: E402
import main as algo              # noqa: E402


# --------------------------------------------------------------------------- #
# Fixed scene constants
# --------------------------------------------------------------------------- #
W, H = 1920, 1080
FOV_X_DEG = 5.0
BODY_LEN = 30.0      # L1 (m)
WING_SPAN = 40.0     # L2 (m)
RANGE_D = 2000.0     # range to the body centre (m); kept exact (no range noise)
VIEW_ANGLE_BAND = (20.0, 70.0)   # deg between body axis and line of sight

ALGORITHMS = ["#1", "#2", "Joint with wings"]
ALGO_COLORS = {"#1": "#1f77b4", "#2": "#ff7f0e", "Joint with wings": "#2ca02c"}

# Monte-Carlo sweep defaults: alpha x (2D px) x (velocity deg).
DEFAULT_ALPHAS = [0.3, 0.5, 0.8]
PX_LEVELS = [0.0, 5.0, 10.0, 20.0]       # 2D keypoint noise (pixels)
V_LEVELS = [0.0, 2.0, 5.0, 10.0]         # velocity-direction noise (degrees)
DEFAULT_NOISE_LEVELS = [(px, v) for px in PX_LEVELS for v in V_LEVELS]  # 16
DEFAULT_HIST_NOISE = (10.0, 5.0)         # noise cell the histograms are drawn at


def _camera():
    fov_y = np.rad2deg(2.0 * np.arctan(np.tan(np.deg2rad(FOV_X_DEG) / 2.0) * H / W))
    return {"fov_X_deg": float(FOV_X_DEG), "fov_Y_deg": float(fov_y),
            "H_pixels": H, "W_pixels": W}


def _xyz(d):
    return np.array([d["X"], d["Y"], d["Z"]])


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #
def random_aircraft(rng, cam, alpha):
    """A random GT aircraft with wing-attachment point ``alpha``.

    Returns the 4 keypoints (m), the unit velocity (body axis) and the body
    centre. Orientation is uniform; the body centre sits at range RANGE_D along
    a random in-frame viewing ray; the view angle (body axis vs line of sight)
    is kept inside VIEW_ANGLE_BAND. For alpha != 0.5 the wing pair is shifted
    toward the nose (>0.5) or tail (<0.5) along the body, so the wing midpoint
    is no longer at the body centre (nor at range RANGE_D) -- the regime where
    the sequential wings solver's midpoint assumption breaks.
    """
    fx, fy, cx, cy = aio.camera_intrinsics(cam)
    while True:
        R = Rotation.random(random_state=rng).as_matrix()
        upx = rng.uniform(0.3 * W, 0.7 * W)
        vpx = rng.uniform(0.3 * H, 0.7 * H)
        c = np.array([(upx - cx) / fx, (vpx - cy) / fy, 1.0])
        t = RANGE_D * c / np.linalg.norm(c)         # body centre at range D
        ang = np.degrees(np.arccos(abs(R[:, 1] @ t) / RANGE_D))
        if VIEW_ANGLE_BAND[0] < ang < VIEW_ANGLE_BAND[1]:
            break
    body, wing = R[:, 1], R[:, 0]                    # tail->nose, left->right
    P1 = t - body * (BODY_LEN / 2.0)                 # tail
    P2 = t + body * (BODY_LEN / 2.0)                 # nose
    wing_mid = t + body * (alpha - 0.5) * BODY_LEN   # wing station along body
    P3 = wing_mid - wing * (WING_SPAN / 2.0)         # left tip
    P4 = wing_mid + wing * (WING_SPAN / 2.0)        # right tip
    return [P1, P2, P3, P4], body.copy(), t


def build_doc(cam, pts3d, V, sig_px, sig_vdeg, rng):
    """A solver document with GT + noisy measurements (range left exact)."""
    fx, fy, cx, cy = aio.camera_intrinsics(cam)
    px = [aio.project_pixel(P, fx, fy, cx, cy) for P in pts3d]
    px_noisy = [p + rng.normal(0.0, sig_px, 2) if sig_px else p for p in px]
    if sig_vdeg:
        Vn = V + rng.normal(0.0, np.deg2rad(sig_vdeg), 3)
        Vn = Vn / np.linalg.norm(Vn)
    else:
        Vn = V
    return {
        "Camera_parameters": cam,
        "Coordinates_3D": {
            name: aio.variant_block(variants=aio.VARIANTS_3D, GT=aio.vec3(P))
            for name, P in zip(aio.KEYPOINTS_3D, pts3d)},
        "Coordinates_2D": {
            name: aio.variant_block(GT=aio.vec2(p), Noisy_GT=aio.vec2(pn))
            for name, p, pn in zip(aio.KEYPOINTS_2D, px, px_noisy)},
        "Velocity_vector_3D": aio.variant_block(GT=aio.vel(V),
                                                Noisy_GT=aio.vel(Vn)),
        "Range_meters": aio.variant_block(GT=aio.scalar(RANGE_D),
                                          Noisy_GT=aio.scalar(RANGE_D)),
    }


# --------------------------------------------------------------------------- #
# Per-sample error
# --------------------------------------------------------------------------- #
def sample_error(doc):
    """Err = mean over the four keypoints of ||GT_i - Computed_i|| (metres)."""
    errs = [float(np.linalg.norm(_xyz(doc["Coordinates_3D"][k]["Computed"])
                                 - _xyz(doc["Coordinates_3D"][k]["GT"])))
            for k in aio.KEYPOINTS_3D]
    return float(np.mean(errs))


# --------------------------------------------------------------------------- #
# Monte-Carlo run
# --------------------------------------------------------------------------- #
def run(noise_levels, alphas, n_trials=100, seed=0):
    """{(alpha, sig_px, sig_vdeg): {algorithm: [Err per sample]}}.

    All algorithms solve the SAME noisy document per sample (paired comparison).
    """
    rng = np.random.default_rng(seed)
    cam = _camera()
    results = {}
    for alpha in alphas:
        for sig_px, sig_vdeg in noise_levels:
            acc = {a: [] for a in ALGORITHMS}
            for _ in range(n_trials):
                pts, V, _t = random_aircraft(rng, cam, alpha)
                base = build_doc(cam, pts, V, sig_px, sig_vdeg, rng)
                for a in ALGORITHMS:
                    doc = copy.deepcopy(base)
                    # fix_flip off: this benchmark uses random aircraft at
                    # arbitrary orientations (some inverted), so the "tail up"
                    # prior would corrupt otherwise-correct solutions -- it
                    # measures the raw solvers.
                    algo.solve_document(doc, params={"input_noisy": True,
                                                     "head_tail_solution": a,
                                                     "fix_flip": False})
                    acc[a].append(sample_error(doc))
            results[(alpha, sig_px, sig_vdeg)] = acc
    return results


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _mean_std(acc):
    """{algorithm: (mean Err, population std Err)}."""
    return {a: (float(np.mean(acc[a])), float(np.std(acc[a])))  # ddof=0
            for a in ALGORITHMS}


def print_report(results, n_trials):
    print(f"\nMonte-Carlo algorithm comparison — {n_trials} samples per setting; "
          f"Err = mean 3D keypoint error (m), mean ± population std.")
    print(f"Aircraft {BODY_LEN:.0f} m body / {WING_SPAN:.0f} m span at "
          f"{RANGE_D:.0f} m; range measured exactly.\n")
    print(f"  {'alpha':>5} {'px':>4} {'vel':>4} | "
          + "  ".join(f"{a:^15}" for a in ALGORITHMS))
    for (alpha, sx, sv), acc in results.items():
        ms = _mean_std(acc)
        cells = "  ".join(f"{ms[a][0]:6.3f}±{ms[a][1]:5.3f}" for a in ALGORITHMS)
        print(f"  {alpha:5.2f} {sx:4.0f} {sv:4.0f} | {cells}")
    print()


def write_error_table_csv(results, n_trials, path):
    """One row per setting: mean + population std of Err per algorithm."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tags = {"#1": "1", "#2": "2", "Joint with wings": "joint"}
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["alpha", "sigma_px", "sigma_vdeg", "n_samples"]
                   + [f"mean_err_{tags[a]}_m" for a in ALGORITHMS]
                   + [f"std_err_{tags[a]}_m" for a in ALGORITHMS])
        for (alpha, sx, sv), acc in results.items():
            ms = _mean_std(acc)
            w.writerow([alpha, sx, sv, n_trials]
                       + [f"{ms[a][0]:.6f}" for a in ALGORITHMS]
                       + [f"{ms[a][1]:.6f}" for a in ALGORITHMS])
    print(f"Wrote {path}")


def plot_histograms(results, alphas, hist_noise, n_trials, path):
    """One image: Err distribution per algorithm, one row per alpha."""
    sx, sv = hist_noise
    nrow = len(alphas)
    fig, axes = plt.subplots(nrow, 1, figsize=(8, 2.9 * nrow), squeeze=False)
    for i, alpha in enumerate(alphas):
        ax = axes[i][0]
        acc = results[(alpha, sx, sv)]
        data = {a: np.asarray(acc[a]) for a in ALGORITHMS}
        hi = max(np.percentile(np.concatenate(list(data.values())), 99.0), 1e-6)
        bins = np.linspace(0.0, hi, 40)
        for a in ALGORITHMS:
            med = float(np.median(data[a]))
            ax.hist(data[a], bins=bins, histtype="step", linewidth=1.7,
                    color=ALGO_COLORS[a], label=f"{a}  (med {med:.2f} m)")
            ax.axvline(med, color=ALGO_COLORS[a], linestyle=":", linewidth=1.0)
        ax.set_title(f"α = {alpha:.2f}", fontsize=10)
        ax.set_xlabel("Err = mean 3D keypoint error to GT (m)")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)
    fig.suptitle("Per-sample 3D error distribution — "
                 f"2D {sx:.1f} px, velocity {sv:.1f} deg, {n_trials} samples/α",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=100,
                        help="Monte-Carlo samples per (alpha, noise) setting")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    parser.add_argument("--hist-noise", type=float, nargs=2,
                        metavar=("PX", "DEG"), default=list(DEFAULT_HIST_NOISE),
                        help="noise level the histograms are drawn at")
    parser.add_argument("--outdir", default=os.path.join(here, "outputs"),
                        help="output directory")
    args = parser.parse_args()

    noise_levels = list(DEFAULT_NOISE_LEVELS)
    hist_noise = (args.hist_noise[0], args.hist_noise[1])
    if hist_noise not in noise_levels:         # make sure it was simulated
        noise_levels.append(hist_noise)

    results = run(noise_levels, DEFAULT_ALPHAS, n_trials=args.trials,
                  seed=args.seed)
    print_report(results, args.trials)
    write_error_table_csv(results, args.trials,
                          os.path.join(args.outdir, "algorithm_comparison.csv"))
    plot_histograms(results, DEFAULT_ALPHAS, hist_noise, args.trials,
                    os.path.join(args.outdir, "algorithm_comparison_hist.png"))


if __name__ == "__main__":
    main()
