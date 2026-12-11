"""
analyze_filter_sensitivity.py

Deep sensitivity analysis of the (now causal) temporal trajectory filter on the
TEST4 scenario: how the post-filter **2D** and **3D** reconstruction errors (vs
GT) depend on the pose-smoothing strength and the geometry mode, and what the
best settings are for each target.

Setup (fixed):
  * scenario  = inputs/TEST4 (real flight path), capped to --frames
  * per-frame solve = "joint constrained" with confidence weights in [0.5, 1]
  * noise     = 2D 3 px sigma, velocity 3 deg sigma (range exact)
  * the filter is CAUSAL (forward-only), as a live tracker would be

Sweep (crossed):
  * pose smoothing: Kalman process-noise q in a grid, and polynomial (window,
    degree) in a grid  (q small / wide window = heavy smoothing)
  * geometry_mode:  constant | per_frame | filter

For every configuration we measure, against GT and averaged over --trials noise
realisations:
  * 2D error = mean || project(filtered keypoint) - GT pixel ||   (px)
  * 3D error = mean || GT keypoint - filtered keypoint ||          (m)

Outputs (docs/):
  filter_sensitivity_TEST4.csv    full table (per config, both errors + std)
  filter_sensitivity_pareto.png   2D-vs-3D Pareto scatter (coloured by geometry)
  filter_sensitivity_geom.png     error vs smoothing strength, per geometry mode
  filter_sensitivity_TEST4.md     the written report + recommendations

Usage:
  python analyze_filter_sensitivity.py [--frames N] [--trials T] [--seed S]
"""

import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import main_compare_filters as mcf  # noqa: E402  (reuses run / summarise)

GEOMS = ["constant", "per_frame", "filter"]
GEOM_COLOR = {"constant": "#1a7f37", "per_frame": "#b00020", "filter": "#1f77b4"}

# Pose-smoothing settings (q = Kalman process noise for pos & ang; small = heavy
# smoothing. poly (window, degree) = trailing-window fit; wide = heavy smoothing).
KAL_Q = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
POLY_WD = [(5, 1), (9, 1), (5, 2), (9, 2), (15, 2), (21, 2)]


def pose_settings():
    out = []
    for q in KAL_Q:
        out.append((f"kal q={q:g}", {"method": "kalman",
                                     "process_noise_pos": q,
                                     "process_noise_ang": q}))
    for w, d in POLY_WD:
        out.append((f"poly w{w}d{d}", {"method": "poly",
                                       "window_size": w, "poly_degree": d}))
    return out


def build_configs():
    cfgs = []
    for pname, pd in pose_settings():
        for g in GEOMS:
            cfgs.append({"name": f"{pname} | {g}", "geometry_mode": g, **pd})
    return cfgs


def _std(vals):
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.std(vals)) if vals else np.nan


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_pareto(rows, base2, base3, best2, best3, path):
    fig, ax = plt.subplots(figsize=(9, 7))
    for g in GEOMS:
        xs = [r["acc3_a"] for r in rows if r["geom"] == g]
        ys = [r["acc2_a"] for r in rows if r["geom"] == g]
        ax.scatter(xs, ys, s=40, color=GEOM_COLOR[g], label=f"geom={g}",
                   alpha=0.8, edgecolor="k", linewidth=0.4)
    ax.scatter([base3], [base2], marker="*", s=320, color="black",
               label="Computed (no filter)", zorder=5)
    for r, c in ((best3, "#1a7f37"), (best2, "#8000ff")):
        ax.annotate(r["name"], (r["acc3_a"], r["acc2_a"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8,
                    color=c, fontweight="bold")
        ax.scatter([r["acc3_a"]], [r["acc2_a"]], s=140, facecolor="none",
                   edgecolor=c, linewidth=2.0, zorder=6)
    ax.set_xlabel("3D keypoint error to GT (m)  — lower is better")
    ax.set_ylabel("2D reprojection error to GT (px)  — lower is better")
    ax.set_title("Filter sensitivity on TEST4 (3 px / 3°): 2D vs 3D error\n"
                 "each point = one configuration; star = unfiltered baseline")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_geom(rows, base2, base3, path):
    """Error vs smoothing strength, one line per geometry mode (poses in the
    fixed sweep order: Kalman heavy->light, then polynomials)."""
    order = [p for p, _ in pose_settings()]
    fig, (a2, a3) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for g in GEOMS:
        by = {r["pose"]: r for r in rows if r["geom"] == g}
        y2 = [by[p]["acc2_a"] for p in order]
        y3 = [by[p]["acc3_a"] for p in order]
        a2.plot(order, y2, "-o", color=GEOM_COLOR[g], label=f"geom={g}", ms=4)
        a3.plot(order, y3, "-o", color=GEOM_COLOR[g], label=f"geom={g}", ms=4)
    a2.axhline(base2, color="black", ls="--", lw=1, label="Computed (no filter)")
    a3.axhline(base3, color="black", ls="--", lw=1, label="Computed (no filter)")
    a2.set_ylabel("2D error to GT (px)")
    a3.set_ylabel("3D error to GT (m)")
    a2.set_title("Error vs pose-smoothing setting, per geometry mode (TEST4, 3px/3°)")
    for a in (a2, a3):
        a.grid(True, linestyle=":", alpha=0.5)
        a.legend(fontsize=8)
    a3.set_xticks(np.arange(len(order)))
    a3.set_xticklabels(order, rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def full_params(row_name):
    """Recover a filter_params dict from a config name (for the recommendation)."""
    pose, geom = [s.strip() for s in row_name.split("|")]
    for pname, pd in pose_settings():
        if pname == pose:
            import trajectory_filter as tf
            return tf.filter_params(override={**pd, "geometry_mode": geom})
    return None


def write_report(rows, base2, base3, best2, best3, meta, path):
    def line(r):
        return (f"| {r['name']:<20} | {r['acc2_a']:6.2f} | {r['acc3_a']:6.3f} | "
                f"{r['impr2']:5.1f} | {r['impr3']:5.1f} |")
    by2 = sorted(rows, key=lambda r: r["acc2_a"])
    by3 = sorted(rows, key=lambda r: r["acc3_a"])

    def rec_block(r, target):
        p = full_params(r["name"])
        keys = ["method", "geometry_mode", "channels"]
        if p["method"] == "kalman":
            keys += ["process_noise_pos", "process_noise_ang",
                     "meas_noise_pos_m", "meas_noise_ang_deg"]
        else:
            keys += ["window_size", "poly_degree"]
        if p["geometry_mode"] == "filter":
            keys += ["process_noise_geom", "meas_noise_geom"]
        kv = "\n".join(f"  - {k} = {p[k]}" for k in keys)
        return (f"**Recommended for {target}: `{r['name']}`**\n\n"
                f"- 2D error to GT: **{r['acc2_a']:.2f} px** "
                f"(baseline {base2:.2f}, Δ {r['impr2']:+.1f}%)\n"
                f"- 3D error to GT: **{r['acc3_a']:.3f} m** "
                f"(baseline {base3:.3f}, Δ {r['impr3']:+.1f}%)\n\n"
                f"Set Filter Params:\n{kv}\n")

    md = []
    md.append("# Trajectory-filter sensitivity on TEST4 (causal filter)\n")
    md.append(f"- Scenario: `inputs/TEST4`, first **{meta['frames']}** frames, "
              f"**{meta['trials']}** noise realisations (seed {meta['seed']}).")
    md.append(f"- Per-frame solve: **joint constrained**, weights **[0.5, 1]**.")
    md.append(f"- Noise: **2D {meta['px']:g} px**, **velocity {meta['vdeg']:g}°** "
              f"(range exact).")
    md.append(f"- Filter: **causal / forward-only** (forward Kalman, trailing "
              f"polynomial window).")
    md.append(f"- Accepted frames (per trial): ~{meta['n_acc']}; "
              f"rejected/gap frames filled by prediction.\n")
    md.append(f"**Unfiltered baseline (Computed → GT):** "
              f"2D = **{base2:.2f} px**, 3D = **{base3:.3f} m**.\n")

    md.append("## Recommendations\n")
    md.append(rec_block(best2, "minimum 2D error to GT"))
    md.append(rec_block(best3, "minimum 3D error to GT"))

    md.append("## Top 5 by 2D error\n")
    md.append("| config | 2D px | 3D m | Δ2D% | Δ3D% |")
    md.append("|---|---|---|---|---|")
    md += [line(r) for r in by2[:5]]
    md.append("\n## Top 5 by 3D error\n")
    md.append("| config | 2D px | 3D m | Δ2D% | Δ3D% |")
    md.append("|---|---|---|---|---|")
    md += [line(r) for r in by3[:5]]

    md.append("\n## Full results\n")
    md.append("| config | 2D px (±std) | 3D m (±std) | Δ2D% | Δ3D% | beatN% |")
    md.append("|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["pose_idx"], r["geom"])):
        md.append(f"| {r['name']:<20} | {r['acc2_a']:.2f} ± {r['acc2_std']:.2f} "
                  f"| {r['acc3_a']:.3f} ± {r['acc3_std']:.3f} | {r['impr2']:+.1f} "
                  f"| {r['impr3']:+.1f} | {r['bn_all_pct']:.1f} |")

    md.append("\n## Reading the results\n")
    md.append("- **Geometry mode dominates the 3D error.** `constant` (rigid-body "
              "median of BodyLength/WingsSpan/Alpha) collapses the wing-span error, "
              "so it wins or ties for 3D at every smoothing level; `per_frame` keeps "
              "the raw noisy dimensions.\n")
    md.append("- **Pose smoothing trades 2D for 3D.** Lighter smoothing (high "
              "Kalman q / short window) keeps the per-frame 2D fit (best 2D); "
              "heavier smoothing removes depth noise (best 3D) at the cost of lag, "
              "which a causal filter cannot hide.\n")
    md.append("- See `filter_sensitivity_pareto.png` (2D-vs-3D trade-off) and "
              "`filter_sensitivity_geom.png` (error vs smoothing per geometry).\n")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"Wrote {path}")


def write_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "pose", "geometry_mode",
                    "err_2d_px", "err_2d_std", "err_3d_m", "err_3d_std",
                    "improve_2d_pct", "improve_3d_pct", "beats_noise_pct"])
        for r in rows:
            w.writerow([r["name"], r["pose"], r["geom"],
                        f"{r['acc2_a']:.4f}", f"{r['acc2_std']:.4f}",
                        f"{r['acc3_a']:.4f}", f"{r['acc3_std']:.4f}",
                        f"{r['impr2']:.2f}", f"{r['impr3']:.2f}",
                        f"{r['bn_all_pct']:.2f}"])
    print(f"Wrote {path}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=int, default=3000)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--px", type=float, default=3.0)
    p.add_argument("--vdeg", type=float, default=3.0)
    p.add_argument("--scenario", default=os.path.join(here, "inputs", "TEST4"))
    p.add_argument("--docs", default=os.path.join(here, "docs"))
    args = p.parse_args()

    configs = build_configs()
    pose_order = {p: i for i, (p, _) in enumerate(pose_settings())}
    weights = {"disable_weights": False, "min_weight": 0.5, "max_weight": 1.0}
    print(f"Configs: {len(configs)}  (frames={args.frames}, trials={args.trials})")

    acc, before_acc, _demo = mcf.run(
        configs, args.trials, 0, args.px, args.vdeg, 0.0, 0.0,
        "joint constrained", args.seed, scenario_dir=args.scenario,
        max_frames=args.frames, weights=weights)
    rows = mcf.summarise(configs, acc, before_acc)
    for r in rows:
        r["pose"], r["geom"] = [s.strip() for s in r["name"].split("|")]
        r["pose_idx"] = pose_order[r["pose"]]
        r["acc2_std"] = _std(acc[r["name"]]["acc2_a"])
        r["acc3_std"] = _std(acc[r["name"]]["acc3_a"])

    base2 = float(np.mean(before_acc["acc2"]))
    base3 = float(np.mean(before_acc["acc3"]))
    best2 = min(rows, key=lambda r: r["acc2_a"])
    best3 = min(rows, key=lambda r: r["acc3_a"])
    n_acc = int(np.mean(before_acc["n_acc"])) if before_acc["n_acc"] else 0
    meta = {"frames": args.frames, "trials": args.trials, "seed": args.seed,
            "px": args.px, "vdeg": args.vdeg, "n_acc": n_acc}

    write_csv(rows, os.path.join(args.docs, "filter_sensitivity_TEST4.csv"))
    plot_pareto(rows, base2, base3, best2, best3,
                os.path.join(args.docs, "filter_sensitivity_pareto.png"))
    plot_geom(rows, base2, base3,
              os.path.join(args.docs, "filter_sensitivity_geom.png"))
    write_report(rows, base2, base3, best2, best3, meta,
                 os.path.join(args.docs, "filter_sensitivity_TEST4.md"))

    print(f"\nBaseline Computed: 2D {base2:.2f} px, 3D {base3:.3f} m")
    print(f"BEST 2D: {best2['name']:<22} 2D {best2['acc2_a']:.2f} px, "
          f"3D {best2['acc3_a']:.3f} m")
    print(f"BEST 3D: {best3['name']:<22} 2D {best3['acc2_a']:.2f} px, "
          f"3D {best3['acc3_a']:.3f} m")


if __name__ == "__main__":
    main()
