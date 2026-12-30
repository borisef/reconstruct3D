"""
main.py

Solver / algorithm library for the JSON-based aircraft 3D-2D reconstruction,
plus a small command-line solve driver. This module holds the core reconstruction
API (``solve_document``, ``algo_params``, ``aircraft_stats``, ``results_block``,
``HEAD_TAIL_OPTIONS`` ...) and is imported as ``algo`` by the GUI and the
comparison tool. The project's entry points are:

    main.py                     -- this file: solve one JSON from the CLI (below)
    main_GUI.py                 -- launch the interactive matplotlib viewer
    main_compare_algorithms.py  -- run the Monte-Carlo algorithm comparison

Usage (solve CLI):
    python main.py [INPUT_JSON] [OUTPUT_JSON] [--gt] [--head-tail CHOICE]

Reads an input document (see aircraft_io.py for the schema), solves for the 3D
keypoints from the 2D pixel measurements + velocity + range, and writes an
output document in the *exact same format*, extended with:

    Coordinates_3D.*.Computed : the ONE solution of this run
    Coordinates_2D.*.Computed : that solution reprojected to pixels
    Algorithm_parameters      : the parameters the solver ran with
    Results                   : 2D reprojection-error + 3D summary tables
    Rejection                 : "joint constrained" verdict (reject flag + reason
                                codes + per-output usable flags); None otherwise

Algorithm parameters (defaults in DEFAULT_ALGO_PARAMS, overridable per call
and persisted in the document):

    input_noisy        : True -> solve from Noisy_GT (2D + velocity + range),
                         False -> solve from GT.
    head_tail_solution : "#1" | "#2" | "Average" | "Joint with wings".
                         The body (head/tail) has two equivalent closed-form
                         solutions (paper Part I): "#1" direction first, "#2"
                         range first; "Average" is the midpoint of both
                         (wings always from the separate wings solver).
                         "Joint with wings" instead fits all four keypoints in
                         one least-squares problem (paper Part II): body and
                         wings share one pose and the wing attachment point is
                         estimated rather than assumed at the body midpoint.
                         "joint constrained" adds physical bounds, a robust loss
                         and a reject/accept verdict (paper Part III); it writes
                         the Rejection block below.

Everything else (Camera_parameters, GT values, the 2D GT/Noisy_GT pixels,
velocity and range) is carried through unchanged. 3D keypoints carry no
Noisy_GT -- the noisy inputs are 2D + velocity + range.

Defaults: INPUT_JSON = inputs/aircraft_input.json,
          OUTPUT_JSON = outputs/aircraft_output.json.
"""

import argparse
import os
import sys

import numpy as np

import aircraft_io as aio
import reconstruction_utils as ru


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(HERE, "inputs", "aircraft_input.json")
DEFAULT_OUTPUT = os.path.join(HERE, "outputs", "aircraft_output.json")

# The constrained joint solver (bounds + confidence weights + rejection) is the
# reference implementation in docs/joint_solver.py; make it importable here.
_DOCS = os.path.join(HERE, "docs")
if _DOCS not in sys.path:
    sys.path.insert(0, _DOCS)
from joint_solver import solve_joint, OUTLIER_MODES  # noqa: E402

HEAD_TAIL_OPTIONS = ["#1", "#2", "Average", "Joint with wings",
                     "joint constrained"]
# Which velocity vector feeds the solvers. "corrected_by_2D_vel_vec" replaces
# the noisy velocity's image-plane azimuth with the clean 2D tail->nose
# direction (keeping its depth tilt); see ru.correct_velocity_with_2d.
VELOCITY_OPTIONS = ["vel_vec", "corrected_by_2D_vel_vec"]
# Which point the measured range refers to. "auto" reads the document's own
# "Range_reference" field (set by data loaders, e.g. the TEST4 scenario whose
# metadata range is to the wing midpoint) and falls back to the paper's
# "body_center". See ru.RANGE_REFERENCES.
RANGE_REFERENCE_OPTIONS = ["auto"] + list(ru.RANGE_REFERENCES)
# Robust scipy loss applied to the reprojection residuals of "joint
# constrained" (see docs/joint_solver.py / paper Part III).
LOSS_OPTIONS = ["linear", "soft_l1", "huber"]
# How a single gross-outlier keypoint is handled (joint_solver.OUTLIER_MODES).
OUTLIER_MODE_OPTIONS = list(OUTLIER_MODES)

# Joint-solution measurement weights. Only the ratio sigma_px/sigma_V_deg
# matters for the estimate; both joint solvers ("Joint with wings" and "joint
# constrained") read them from the parameters below.
JOINT_SIGMA_PX = 5.0       # assumed keypoint noise, pixels
JOINT_SIGMA_V_DEG = 4.0    # assumed velocity-direction noise, degrees

# NOTE: DEFAULT_ALGO_PARAMS below is the PRODUCT / GUI default -- what the app
# runs and what the parameter dialogs (and their "Defaults" button) restore. It
# is deliberately distinct from joint_solver.DEFAULT_SOLVER_PARAMS, the solver's
# conservative library fallback used only when solve_joint is called WITHOUT
# explicit args (e.g. unit tests). The app always passes these explicit values,
# so the solver fallback never drives app behavior; the two may differ on purpose.

DEFAULT_ALGO_PARAMS = {
    # --- shared across all solutions -------------------------------------
    "input_noisy": True,              # solve from Noisy_GT (else GT)
    # Filter the trajectory in a gimbal-stabilized world frame (undoes a
    # re-pointing / lock-delta camera). Off -> filter in the camera frame as
    # before; needs a per-frame gimbal pose (see trajectory_filter).
    "use_stabilizer_filter": True,
    "head_tail_solution": "joint constrained",   # see HEAD_TAIL_OPTIONS
    "velocity_source": "corrected_by_2D_vel_vec",  # see VELOCITY_OPTIONS
    "range_reference": "auto",        # see RANGE_REFERENCE_OPTIONS
    # (the up/down flip fix is a separate multi-frame step: flip_fix.py)
    # --- measurement noise model: joint solvers, the 2D velocity ---------
    # --- correction (fusion weights) and the FixFlip branch costs ---------
    "sigma_px": JOINT_SIGMA_PX,       # keypoint noise [px]
    "sigma_V_deg": JOINT_SIGMA_V_DEG, # velocity-direction noise [deg]
    # --- "joint constrained" only: bounds (physical limits) --------------
    # ratio_max is a PHYSICAL sanity bound, not a likely value: k=5 spans wide
    # deltas (L1/L2 ~ 1/5) to long bodies (~5), so it only fires on genuinely
    # impossible shapes. k=3 was too tight -- it clamped real wide-wing targets
    # (e.g. TEST4, L1/L2 = 10/20 = 0.5) and rejected good frames. See the paper's
    # "set every bound at the physical limit, never at the expected value".
    "ratio_max": 5.0,                 # k in (1/k)L2 <= L1 <= k L2; blank=off
    "alpha_min": -1.0,                # wing attachment point box [-1, 1]
    "alpha_max": 1.0,
    "L1_min": 0.5,                    # absolute body-length box [m]; blank=off
    "L1_max": 100.0,
    "L2_min": 0.5,                    # absolute wingspan box [m]; blank=off
    "L2_max": 100.0,
    # --- "joint constrained" only: robustness ----------------------------
    "loss": "huber",                  # see LOSS_OPTIONS
    "f_scale": 5.0,                   # soft threshold of the robust loss [sigma]
    # How a single gross-outlier keypoint (one point off by >>noise) is handled
    # once a frame is rejected as inconsistent. A >5 sigma point can be DETECTED
    # but not reliably LOCALISED from one frame (the cross model has only 2 DOF of
    # redundancy), so the default 'flag' only reports a best-guess outlier_idx and
    # keeps the frame rejected -- the multi-frame pipeline then fills it. See
    # joint_solver.OUTLIER_MODES: 'off' / 'flag' / 'robust' / 'drop' ('drop' is
    # the experimental single-frame salvage, weight-to-0 + refit).
    "outlier_mode": "robust",         # see OUTLIER_MODES
    "outlier_sigma": 5.0,             # ('drop') drop a keypoint past this many sigma
    # Causal MULTI-FRAME 2D outlier detection (the reliable one): a keypoint that
    # jumps many sigma for one frame in an otherwise-smooth track is dropped from
    # that frame's solve. Runs in the scenario pipeline (Solve Full); see
    # temporal_outliers. ~99% recall at <1% false positives on TEST4.
    "temporal_outliers": True,        # enable causal multi-frame outlier dropping
    "temporal_outlier_sigma": 6.0,    # flag a keypoint past this many sigma from its track
    # --- "joint constrained" only: rejection thresholds / gates ----------
    # p_value=1e-5 makes the chi-square fit test reject only GROSS
    # inconsistencies (bad keypoint, swapped labels, velocity off the body).
    # The stricter 1e-3 flagged frames whose only fault was a noise model a bit
    # tighter than the data (set sigma_px / sigma_V_deg to the real noise to
    # tighten it back up).
    "p_value": 1e-5,                  # chi-square consistency test
    "cond_max": 1e30,                 # ill-conditioning safety net (1e30 = effectively off)
    "gate_px": 120.0,                 # min projected body/wing length [px]
    "gate_angle_min_deg": 45.0,       # nose-on gate (L1 unreliable below); view is in [0,90]
    "gate_angle_max_deg": 80.0,       # broadside gate (L2/roll above)
    "gate_sigma_alpha": 0.9,          # alpha observability gate (0.9 = effectively off)
    "plausible_L_min": 0.5,           # NONPHYSICAL sanity range for L1, L2 [m]
    "plausible_L_max": 100.0,
}

# Per-keypoint confidence weights for "joint constrained" (the Set Weights form).
# Weights derive from the random keypoint offset; see compute_weights(). NOTE:
# this is the only solver input derived from 2D GT ("cheating" -- a synthetic
# oracle); set disable_weights=True for real or fair-evaluation runs.
WEIGHT_RELATION_OPTIONS = ["linear", "pow2", "sqrt"]
DEFAULT_WEIGHT_PARAMS = {
    "disable_weights": False,             # True -> all weights 1 (scores=None)
    "min_weight": 0.5,
    "max_weight": 1.0,
    "error2weight_relation": "linear",    # see WEIGHT_RELATION_OPTIONS
    "probability_random_weight": 0.25,    # per-keypoint chance of a random weight
}

# Parameters coerced to a float (must always be present / non-blank).
_REQUIRED_FLOAT_PARAMS = (
    "sigma_px", "sigma_V_deg", "alpha_min", "alpha_max", "f_scale",
    "outlier_sigma", "temporal_outlier_sigma",
    "p_value", "cond_max", "gate_px", "gate_angle_min_deg",
    "gate_angle_max_deg", "gate_sigma_alpha", "plausible_L_min",
    "plausible_L_max")
# Parameters coerced to a float OR None (blank disables the bound).
_OPTIONAL_FLOAT_PARAMS = ("ratio_max", "L1_min", "L1_max", "L2_min", "L2_max")


def _opt_float(x):
    """float(x), but None/"" -> None (a disabled optional bound)."""
    if x is None or (isinstance(x, str) and x.strip() == ""):
        return None
    return float(x)


def algo_params(doc=None, override=None):
    """Effective algorithm parameters: defaults <- doc block <- override.

    Unknown keys are ignored so documents stay forward-compatible. Numeric
    parameters are coerced to float (the optional size/ratio bounds to float or
    None); an invalid head_tail_solution / velocity_source / loss raises
    ValueError, as does a non-numeric required parameter.
    """
    p = dict(DEFAULT_ALGO_PARAMS)
    for src in ((doc or {}).get("Algorithm_parameters") or {}, override or {}):
        p.update({k: v for k, v in src.items() if k in p})
    if p["head_tail_solution"] not in HEAD_TAIL_OPTIONS:
        raise ValueError(f"head_tail_solution must be one of "
                         f"{HEAD_TAIL_OPTIONS}, got {p['head_tail_solution']!r}")
    if p["velocity_source"] not in VELOCITY_OPTIONS:
        raise ValueError(f"velocity_source must be one of "
                         f"{VELOCITY_OPTIONS}, got {p['velocity_source']!r}")
    if p["loss"] not in LOSS_OPTIONS:
        raise ValueError(f"loss must be one of {LOSS_OPTIONS}, got {p['loss']!r}")
    if p["range_reference"] not in RANGE_REFERENCE_OPTIONS:
        raise ValueError(f"range_reference must be one of "
                         f"{RANGE_REFERENCE_OPTIONS}, got {p['range_reference']!r}")
    if p["outlier_mode"] not in OUTLIER_MODE_OPTIONS:
        raise ValueError(f"outlier_mode must be one of "
                         f"{OUTLIER_MODE_OPTIONS}, got {p['outlier_mode']!r}")
    p["input_noisy"] = bool(p["input_noisy"])
    p["use_stabilizer_filter"] = bool(p["use_stabilizer_filter"])
    p["temporal_outliers"] = bool(p["temporal_outliers"])
    try:
        for k in _REQUIRED_FLOAT_PARAMS:
            p[k] = float(p[k])
        for k in _OPTIONAL_FLOAT_PARAMS:
            p[k] = _opt_float(p[k])
    except (TypeError, ValueError):
        raise ValueError(f"parameter {k!r} must be a number, got {p[k]!r}")
    return p


def _range_or_none(lo, hi):
    """(lo, hi) for solve_joint, or None when either end is unset."""
    return None if lo is None or hi is None else (float(lo), float(hi))


def rejection_block(res):
    """JSON-serialisable rejection summary from a ``solve_joint`` result dict.

    Carries the verdict (``reject`` + reason codes), the per-output ``usable``
    flags and the diagnostics the GUI surfaces (view angle, cost/dof,
    conditioning, projected lengths). Kept as its own document block
    (``doc["Rejection"]``) so the Results block schema is unchanged.
    """
    def _f(x):
        return None if x is None else float(x)
    return {
        "reject": bool(res["reject"]),
        "reasons": list(res["reasons"]),
        "hard_reasons": list(res["hard_reasons"]),
        "soft_reasons": list(res["soft_reasons"]),
        "usable": {k: bool(v) for k, v in res["usable"].items()},
        "outlier_idx": None if res.get("outlier_idx") is None else int(res["outlier_idx"]),
        "view_angle_deg": _f(res.get("view_angle_deg")),
        "cost": _f(res.get("cost")),
        "dof": None if res.get("dof") is None else int(res["dof"]),
        "axis_dot": _f(res.get("axis_dot")),
        "jac_cond": _f(res.get("jac_cond")),
        "body_px": _f(res.get("body_px")),
        "wing_px": _f(res.get("wing_px")),
        "at_bound": bool(res.get("at_bound")),
    }


def weight_params(doc=None, override=None):
    """Effective weight parameters: defaults <- doc block <- override.

    Unknown keys are ignored; the relation is validated and the numbers coerced
    to float (a bad value raises ValueError).
    """
    p = dict(DEFAULT_WEIGHT_PARAMS)
    for src in ((doc or {}).get("Weight_parameters") or {}, override or {}):
        p.update({k: v for k, v in src.items() if k in p})
    if p["error2weight_relation"] not in WEIGHT_RELATION_OPTIONS:
        raise ValueError(f"error2weight_relation must be one of "
                         f"{WEIGHT_RELATION_OPTIONS}, got "
                         f"{p['error2weight_relation']!r}")
    p["disable_weights"] = bool(p["disable_weights"])
    try:
        for k in ("min_weight", "max_weight", "probability_random_weight"):
            p[k] = float(p[k])
    except (TypeError, ValueError):
        raise ValueError(f"weight parameter {k!r} must be a number, got {p[k]!r}")
    return p


def compute_weights(doc, wparams, source="Noisy_GT"):
    """Per-keypoint confidence scores for "joint constrained", or None.

    Weights derive from the random keypoint offset -- the pixel error of each
    ``source`` keypoint vs its GT. This is a SIMULATION ORACLE: it needs GT, so
    it models a detector whose confidence tracks its true error and cannot run
    on real data (use the detector's own scores there).

    WARNING -- this is the ONE place the solver reads 2D GT, and it feeds the
    result (via ``scores``): it is "cheating" in the sense that GT is meant to be
    evaluation-only. It is a deliberate synthetic-experiment tool and MUST be
    disabled (``disable_weights=True``) for any real or fair-evaluation run; with
    ``input_noisy=False`` it is self-neutralising (source==GT -> equal weights).
    Pipeline (paper Part III, Set Weights form):

      1. error per keypoint, e_i = |source_i - GT_i| in pixels;
      2. min-max normalise the four errors to t in [0, 1] (smallest -> 0);
      3. apply the error->weight relation: linear (t), pow2 (t^2) or sqrt;
      4. map to a weight that FALLS with error: max_weight at t = 0 down to
         min_weight at t = 1 (a large added offset -> a small weight);
      5. with probability_random_weight, replace a keypoint's weight by a
         uniform draw in [min_weight, max_weight].

    So the smallest-error keypoint maps to max_weight (most trusted) and the
    largest-error keypoint to min_weight. The random draw is seeded from the
    offset, so the weights are stable for a given noise realisation (display and
    solve agree). Returns ``{p1_tail: w, ...}`` or None when weighting is
    disabled or the GT/``source`` pixels are missing.
    """
    if wparams.get("disable_weights"):
        return None
    errs = []
    for name in aio.KEYPOINTS_2D:
        g = doc["Coordinates_2D"][name].get("GT")
        s = doc["Coordinates_2D"][name].get(source)
        if g is None or s is None:
            return None
        errs.append(float(np.hypot(s["u"] - g["u"], s["v"] - g["v"])))
    errs = np.asarray(errs)
    lo, hi = float(wparams["min_weight"]), float(wparams["max_weight"])
    span = float(errs.max() - errs.min())
    t = (errs - errs.min()) / span if span > 1e-12 else np.zeros(4)
    rel = wparams["error2weight_relation"]
    if rel == "pow2":
        t = t ** 2
    elif rel == "sqrt":
        t = np.sqrt(t)
    w = hi - t * (hi - lo)              # large offset (t->1) -> small weight (lo)
    # Reproducible per noise realisation: seed from the offset magnitudes.
    seed = int(abs(np.sum(errs) * 1e6)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    pr = float(wparams["probability_random_weight"])
    for i in range(4):
        if rng.random() < pr:
            w[i] = rng.uniform(lo, hi)
    return {name: float(w[i]) for i, name in enumerate(aio.KEYPOINTS_2D)}


def _normalized_2d(doc, name, source, fx, fy, cx, cy):
    """Normalized (u, v) of a 2D keypoint variant (stored in pixels)."""
    px = doc["Coordinates_2D"][name][source]
    if px is None:
        raise ValueError(f"Coordinates_2D.{name}.{source} is null; "
                         f"cannot solve from variant '{source}'.")
    return aio.pixel_to_normalized([px["u"], px["v"]], fx, fy, cx, cy)


def corrected_velocity(doc, source, params=None):
    """The 2D-corrected velocity for ``source`` (ndarray shape (3,)), or None.

    Fuses the source velocity's azimuth about the line of sight with the 2D
    tail->nose axis, weighted by the noise model ``sigma_px`` / ``sigma_V_deg``
    of the effective algorithm parameters (``algo_params(doc, params)``), and
    keeps its depth tilt (see ``ru.correct_velocity_with_2d``). Returns None
    when the source velocity or the tail/nose 2D pixels are missing -- so
    callers (the GUI) can show it live without a solve. This is the single
    definition ``solve_document`` also uses for the Computed velocity slot.
    """
    Vd = doc["Velocity_vector_3D"].get(source)
    p1 = doc["Coordinates_2D"]["p1_tail"].get(source)
    p2 = doc["Coordinates_2D"]["p2_nose"].get(source)
    if Vd is None or p1 is None or p2 is None:
        return None
    p = algo_params(doc, params)
    fx, fy, cx, cy = aio.camera_intrinsics(doc["Camera_parameters"])
    uv1 = aio.pixel_to_normalized([p1["u"], p1["v"]], fx, fy, cx, cy)
    uv2 = aio.pixel_to_normalized([p2["u"], p2["v"]], fx, fy, cx, cy)
    V = np.array([Vd["V_x"], Vd["V_y"], Vd["V_z"]])
    return ru.correct_velocity_with_2d(V, uv1, uv2,
                                       sigma_uv=p["sigma_px"] / fx,
                                       sigma_v=np.deg2rad(p["sigma_V_deg"]))


def range_reference(doc, params):
    """The effective range reference ("body_center" / "wing_center") for ``doc``.

    ``params["range_reference"] == "auto"`` defers to the document's own
    ``Range_reference`` field (written by data loaders that know what their
    range measures) and falls back to the paper's ``"body_center"``.
    """
    ref = params.get("range_reference", "auto")
    if ref == "auto":
        ref = (doc or {}).get("Range_reference") or "body_center"
    if ref not in ru.RANGE_REFERENCES:
        raise ValueError(f"Range_reference must be one of {ru.RANGE_REFERENCES},"
                         f" got {ref!r}")
    return ref


def solve_document(doc, params=None, weights=None):
    """Fill the Computed 3D variants in ``doc`` (mutated in place); return it.

    Solves from the 2D pixel keypoints, velocity vector and range of the
    input variant selected by the algorithm parameters (see ``algo_params``:
    defaults, the document's own Algorithm_parameters block, then ``params``).
    Exactly ONE solution is stored per keypoint; the body keypoints use the
    head/tail solution the parameters select. The Computed 2D pixels (the
    solution reprojected through the camera), the effective parameters and
    the Results tables are written into the document as well.
    """
    p = algo_params(doc, params)
    source = "Noisy_GT" if p["input_noisy"] else "GT"
    fx, fy, cx, cy = aio.camera_intrinsics(doc["Camera_parameters"])

    (u1, v1) = _normalized_2d(doc, "p1_tail", source, fx, fy, cx, cy)
    (u2, v2) = _normalized_2d(doc, "p2_nose", source, fx, fy, cx, cy)
    (u3, v3) = _normalized_2d(doc, "p3_left_wing", source, fx, fy, cx, cy)
    (u4, v4) = _normalized_2d(doc, "p4_right_wing", source, fx, fy, cx, cy)

    Vd = doc["Velocity_vector_3D"][source]
    V = np.array([Vd["V_x"], Vd["V_y"], Vd["V_z"]])
    D = doc["Range_meters"][source]
    ref = range_reference(doc, p)

    # Velocity with its azimuth fused with the 2D tail->nose axis (keeps the
    # velocity's depth tilt). Always stored in the Computed velocity slot so the
    # viewer can overlay it; the solvers consume it only when selected.
    V_corr = corrected_velocity(doc, source, params)
    doc["Velocity_vector_3D"]["Computed"] = aio.vel(V_corr)
    if p["velocity_source"] == "corrected_by_2D_vel_vec":
        V = V_corr

    choice = p["head_tail_solution"]
    # Rejection verdict and per-keypoint weights are produced only by "joint
    # constrained"; clear any stale ones so a re-solve with another method does
    # not leave them behind.
    doc["Rejection"] = None
    doc["Weights"] = None
    if choice == "joint constrained":
        # Bounded, weighted single-shot fit with a reject/accept verdict
        # (paper Part III, docs/joint_solver.py). It consumes PIXEL keypoints
        # and a single focal length (square pixels: fx == fy here by design).
        kp_px = np.array([[doc["Coordinates_2D"][name][source]["u"],
                           doc["Coordinates_2D"][name][source]["v"]]
                          for name in aio.KEYPOINTS_2D], dtype=float)
        # Per-keypoint confidence weights (Set Weights); None -> equal weights.
        # NB: compute_weights reads 2D GT (a synthetic oracle, see its docstring)
        # -- the only GT the solver ever consumes; disable_weights=True avoids it.
        wp = weight_params(doc, weights)
        wdict = compute_weights(doc, wp, source)
        scores = (np.array([wdict[name] for name in aio.KEYPOINTS_2D])
                  if wdict is not None else None)
        doc["Weights"] = wdict
        doc["Weight_parameters"] = dict(wp)
        # Temporal (multi-frame) outliers, flagged causally by the pipeline and
        # stored on the doc: DROP those keypoints (weight exactly 0) by scoring them
        # 0 with min_weight 0, so the pose is solved from the clean points only.
        temporal_out = doc.get("Temporal_outliers_2D") or []
        min_weight = 1e-3
        if temporal_out:
            if scores is None:
                scores = np.ones(len(aio.KEYPOINTS_2D))
            for name in temporal_out:
                scores[aio.KEYPOINTS_2D.index(name)] = 0.0
            min_weight = 0.0
        res = solve_joint(
            kp_px, V, D, f=fx, cx=cx, cy=cy,
            sigma_px=p["sigma_px"], sigma_V_deg=p["sigma_V_deg"],
            scores=scores, min_weight=min_weight,
            ratio_max=p["ratio_max"],
            L1_range=_range_or_none(p["L1_min"], p["L1_max"]),
            L2_range=_range_or_none(p["L2_min"], p["L2_max"]),
            alpha_range=(p["alpha_min"], p["alpha_max"]),
            loss=p["loss"], f_scale=p["f_scale"],
            outlier_mode=p["outlier_mode"], outlier_sigma=p["outlier_sigma"],
            p_value=p["p_value"], cond_max=p["cond_max"],
            plausible_L=(p["plausible_L_min"], p["plausible_L_max"]),
            gate_px=p["gate_px"],
            gate_angle_deg=(p["gate_angle_min_deg"], p["gate_angle_max_deg"]),
            gate_sigma_alpha=p["gate_sigma_alpha"],
            range_reference=ref)
        P = np.asarray(res["P"], dtype=float)
        P1, P2, P3, P4 = P[0], P[1], P[2], P[3]
        doc["Rejection"] = rejection_block(res)
    elif choice == "Joint with wings":
        # One least-squares fit of all four keypoints (paper Part II).
        sig_uv = p["sigma_px"] / fx
        sig_v = np.deg2rad(p["sigma_V_deg"])
        P1, P2, P3, P4 = ru.joint_solution(
            u1, v1, u2, v2, u3, v3, u4, v4, V, D, sig_uv=sig_uv, sig_v=sig_v,
            range_reference=ref)
    else:
        # Body: two equivalent closed-form methods (#1 direction-first, #2
        # range-first) or their average. The body solvers take the range to the
        # body midpoint, the wings solver the range to the wing midpoint; when
        # the measured range is to the wings, the body range is derived from it.
        def body_fn(Db):
            if choice == "#1":
                return ru.body_solution1(u1, v1, u2, v2, V, Db)
            if choice == "#2":
                return ru.body_solution2(u1, v1, u2, v2, V, Db)
            P1_s1, P2_s1 = ru.body_solution1(u1, v1, u2, v2, V, Db)
            P1_s2, P2_s2 = ru.body_solution2(u1, v1, u2, v2, V, Db)
            return 0.5 * (P1_s1 + P1_s2), 0.5 * (P2_s1 + P2_s2)

        P3, P4 = ru.wings_solution(u3, v3, u4, v4, V, D)
        D_body = (ru.body_range_from_wing_range(body_fn, P3, P4, D)
                  if ref == "wing_center" else D)
        P1, P2 = body_fn(D_body)

    # The planar up/down (wing-tilt) flip is NOT resolved here: it is the
    # separate FixFlip step (flip_fix.fix_flips; per frame, from the frame's
    # observed fin / velocity). A re-solve invalidates any earlier flip fix
    # and rigid refit (rigid_refit.refit_scenario).
    doc["Flip_fix"] = None
    doc["Rigid_refit"] = None
    doc["Algorithm_parameters"] = dict(p)
    store_computed(doc, (P1, P2, P3, P4), source)
    return doc


def store_computed(doc, P, source=None):
    """Write a solution ``P`` = (P1_tail, P2_nose, P3_left, P4_right) as the
    document's Computed 3D keypoints, with the matching Computed 2D pixels
    (the solution reprojected through the camera) and a fresh Results block.

    ``source`` is the input variant the Results compare against (default: the
    one the document's Algorithm_parameters select). Shared by solve_document
    and the FixFlip step, which swaps a frame's solution after the solve.
    """
    if source is None:
        source = "Noisy_GT" if algo_params(doc)["input_noisy"] else "GT"
    fx, fy, cx, cy = aio.camera_intrinsics(doc["Camera_parameters"])
    c3d = doc["Coordinates_3D"]
    for el3d, Pk in zip(aio.KEYPOINTS_3D, P):
        c3d[el3d]["Computed"] = aio.vec3(Pk)

    # Computed 2D keypoints: the solution reprojected to pixels, so the
    # views (and saved documents) carry computed p1..p4 alongside GT/Noisy.
    c2d = doc["Coordinates_2D"]
    for el3d, el2d in zip(aio.KEYPOINTS_3D, aio.KEYPOINTS_2D):
        Pk = _xyz(c3d[el3d]["Computed"])
        c2d[el2d]["Computed"] = \
            aio.vec2(aio.project_pixel(Pk, fx, fy, cx, cy)) \
            if Pk is not None and Pk[2] > 1e-9 else None

    doc["Results"] = results_block(doc, source)
    return doc


def _xyz(d):
    return None if d is None else np.array([d["X"], d["Y"], d["Z"]])


# --------------------------------------------------------------------------- #
# Results (shared with the GUI's "2D results" / "3D results" views)
# --------------------------------------------------------------------------- #
def aircraft_stats(doc, variant):
    """Summary metrics of one variant's aircraft, or None without a body.

    Returns {"xyz": centre (m), "body_len", and -- when the wing points exist
    -- "wing_span", "cross" (position of the wings crossing along the body:
    0 = tail, 1 = nose, clamped to [0, 1]), "ypr" (yaw/pitch/roll, degrees,
    from ru.compute_6dof) and "R" (the body rotation, columns wing/body/up)}.
    """
    c3d = doc["Coordinates_3D"]
    P1 = _xyz(c3d["P1_tail"].get(variant))
    P2 = _xyz(c3d["P2_nose"].get(variant))
    if P1 is None or P2 is None:
        return None
    P3 = _xyz(c3d["P3_left_wing"].get(variant))
    P4 = _xyz(c3d["P4_right_wing"].get(variant))
    out = {"xyz": 0.5 * (P1 + P2),
           "body_len": float(np.linalg.norm(P2 - P1))}
    if P3 is not None and P4 is not None:
        out["wing_span"] = float(np.linalg.norm(P4 - P3))
        body = P2 - P1
        t = float((0.5 * (P3 + P4) - P1) @ body / (body @ body))
        out["cross"] = min(1.0, max(0.0, t))
        pose = ru.compute_6dof(P1, P2, P3, P4)
        out["ypr"] = np.degrees([pose["yaw"], pose["pitch"], pose["roll"]])
        out["R"] = pose["R"]
    return out


def reprojection_errors_px(doc, source):
    """{p1_tail: |err|, ..., "mean": m} in pixels, or None without data.

    Error of each Computed 3D keypoint, reprojected through the camera,
    against the stored 2D pixels of ``source`` (the measurements that fed the
    solver) -- the table of the GUI's "2D results" view.
    """
    fx, fy, cx, cy = aio.camera_intrinsics(doc["Camera_parameters"])
    errs = {}
    for el3d, el2d in zip(aio.KEYPOINTS_3D, aio.KEYPOINTS_2D):
        P = _xyz(doc["Coordinates_3D"][el3d].get("Computed"))
        ref = doc["Coordinates_2D"][el2d][source]
        if P is None or P[2] <= 1e-9 or ref is None:
            continue
        proj = aio.project_pixel(P, fx, fy, cx, cy)
        errs[el2d] = float(np.linalg.norm(proj - [ref["u"], ref["v"]]))
    if not errs:
        return None
    errs["mean"] = float(np.mean(list(errs.values())))
    return errs


def pixel_errors_2d(doc, variant, reference="GT"):
    """{p1_tail: |err|, ..., "mean": m} in px: variant's 2D pixels vs
    reference's stored 2D pixels, or None without data.

    Unlike reprojection_errors_px (which reprojects Computed 3D points), this
    compares two variants' measured pixels directly -- used to show the noisy
    input's own error against GT alongside the reconstruction's.
    """
    errs = {}
    for el2d in aio.KEYPOINTS_2D:
        a = doc["Coordinates_2D"][el2d][variant]
        b = doc["Coordinates_2D"][el2d][reference]
        if a is None or b is None:
            continue
        errs[el2d] = float(np.linalg.norm([a["u"] - b["u"], a["v"] - b["v"]]))
    if not errs:
        return None
    errs["mean"] = float(np.mean(list(errs.values())))
    return errs


def keypoint_errors_3d(doc):
    """{P1_tail: |GT-Computed|, ..., "mean": m} in metres, or None without data.

    Euclidean distance between each GT and Computed 3D keypoint -- the mean is
    the single reconstruction-error number shown in the GUI's "3D results" view.
    """
    c3d = doc["Coordinates_3D"]
    errs = {}
    for el3d in aio.KEYPOINTS_3D:
        gt = _xyz(c3d[el3d].get("GT"))
        est = _xyz(c3d[el3d].get("Computed"))
        if gt is None or est is None:
            continue
        errs[el3d] = float(np.linalg.norm(gt - est))
    if not errs:
        return None
    errs["mean"] = float(np.mean(list(errs.values())))
    return errs


def _unit(v):
    """v / |v|, or None for a (near-)zero vector."""
    n = float(np.linalg.norm(v))
    return None if n < 1e-9 else v / n


def orientation_errors_deg(doc):
    """{"body_angle": a, "roll": r} in degrees, GT vs Computed pose, or None.

    Geometric decomposition of the attitude error (all four 3D keypoints needed
    in both variants), using the body frame Y = tail->nose, X = left->right wing:

    * body_angle -- the angle between the GT and Computed body axes (the
      combined yaw+pitch pointing error; independent of roll).
    * roll -- the residual twist of the wing axis about the body axis, measured
      in the plane perpendicular to the GT body axis (magnitude, degrees).
    """
    c3d = doc["Coordinates_3D"]

    def pts(variant):
        P = [_xyz(c3d[k].get(variant)) for k in aio.KEYPOINTS_3D]
        return None if any(p is None for p in P) else P

    g, c = pts("GT"), pts("Computed")
    if g is None or c is None:
        return None
    yg, yc = _unit(g[1] - g[0]), _unit(c[1] - c[0])        # tail -> nose
    if yg is None or yc is None:
        return None
    body_angle = float(np.degrees(np.arccos(np.clip(yg @ yc, -1.0, 1.0))))

    # Roll: project both wing axes onto the plane perpendicular to the GT body
    # axis, then take the signed angle between them about that axis.
    def proj(w):
        if w is None:
            return None
        return _unit(w - (w @ yg) * yg)

    xg, xc = proj(_unit(g[3] - g[2])), proj(_unit(c[3] - c[2]))
    if xg is None or xc is None:
        roll = 0.0
    else:
        cr = float(np.clip(xg @ xc, -1.0, 1.0))
        sr = float(np.cross(xg, xc) @ yg)
        roll = abs(float(np.degrees(np.arctan2(sr, cr))))
    return {"body_angle": body_angle, "roll": roll}


def _stats_json(s):
    """JSON-ready form of ``aircraft_stats`` (the 3D-results table row)."""
    if s is None:
        return None
    out = {"XYZ_m": [float(c) for c in s["xyz"]],
           "BodyLength_m": s["body_len"]}
    if "ypr" in s:
        out["YPR_deg"] = [float(c) for c in s["ypr"]]
    if "wing_span" in s:
        out["WingsSpan_m"] = s["wing_span"]
    if "cross" in s:
        out["CrossPoint"] = s["cross"]
    return out


def results_block(doc, source):
    """The Results block: the 2D- and 3D-results-view tables as JSON."""
    err3d = keypoint_errors_3d(doc)
    return {
        "source": source,
        "errors_2D_px": {
            "reference": "GT",
            "computed": reprojection_errors_px(doc, "GT"),
            "noisy": pixel_errors_2d(doc, "Noisy_GT", "GT")
                     if source == "Noisy_GT" else None,
        },
        "errors_3D_m": err3d,
        "mean_error_3D_m": None if err3d is None else err3d["mean"],
        "table_3D": {v: _stats_json(aircraft_stats(doc, v))
                     for v in ("GT", "Computed")},
    }


def report(doc):
    """Print Computed-vs-GT errors for a quick sanity check."""
    np.set_printoptions(precision=3, suppress=True)
    print("Computed vs GT (|err| in metres):")
    for name in aio.KEYPOINTS_3D:
        entry = doc["Coordinates_3D"][name]
        gt, est = _xyz(entry["GT"]), _xyz(entry.get("Computed"))
        if gt is None or est is None:
            continue
        err = np.linalg.norm(gt - est)
        print(f"  {name:<14} est={est}  |err|={err:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default=DEFAULT_INPUT,
                        help="input JSON path")
    parser.add_argument("output", nargs="?", default=DEFAULT_OUTPUT,
                        help="output JSON path")
    parser.add_argument("--gt", action="store_true",
                        help="solve from GT instead of Noisy_GT")
    parser.add_argument("--head-tail", default=None,
                        choices=HEAD_TAIL_OPTIONS,
                        help="which body (head/tail) solution to report")
    args = parser.parse_args()

    override = {}
    if args.gt:
        override["input_noisy"] = False
    if args.head_tail is not None:
        override["head_tail_solution"] = args.head_tail

    doc = aio.load_json(args.input)
    solve_document(doc, params=override or None)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    aio.save_json(args.output, doc)

    p = doc["Algorithm_parameters"]
    print(f"Solved '{args.input}' "
          f"(input={'Noisy_GT' if p['input_noisy'] else 'GT'}, "
          f"head/tail {p['head_tail_solution']})")
    print(f"Wrote  '{args.output}'")
    report(doc)


if __name__ == "__main__":
    main()
