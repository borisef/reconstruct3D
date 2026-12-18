"""FixFlip: resolve the planar up/down (wing-tilt) flip -- and the nose-on
head/tail turn -- frame by frame.

The problem. The velocity fixes the body axis, so the only free attitude DOF
of a planar cross is the roll about that axis. When the body is (nearly)
perpendicular to the line of sight and the wings are near edge-on
("knife-edge", ROLL_UNOBSERVABLE), a wing and its roll mirror
(``ru.upright_mirror``) project almost identically. Under noise the per-frame
solver then sometimes lands on the INVERTED branch: an accepted frame with a
~150-170 deg rotation error. The four keypoints alone cannot fix it: on TEST4
at 1.5 px the inverted branch fits that frame's noise BETTER (0.1-1.5 px rms)
than the true pose (~2 px), so no chi-square choice can be trusted. Nose-on,
the solver can also settle with the nose pointing against the velocity
(BODY_AXIS_FLIPPED): the cross-product velocity residual is zero for both
alignments.

STRICTLY PER FRAME. FixFlip decides and corrects every frame from that frame
alone -- its own keypoints, fin, velocity, range and solved size. No other
frame, past or future, is looked at: frame i's result never changes when any
other frame changes. It runs on every frame with a solution, accepted AND
hard-rejected.

Branches. POSE-ONLY fits (rotation + reference-point bearing, |t| = range;
the same weighted reprojection + velocity-alignment residuals as
``joint_solver``) with the frame's OWN solved L1 / L2 / alpha held fixed are
run: one seeded from the frame's solution ("solved"), one from its roll
mirror ("mirror") and, when the solved nose points against V, one from the
solution turned 180 deg about its wing axis ("head_tail": the wingtips stay,
the nose turns to V). An alternative branch is kept only if it converges more
than ``min_branch_sep_deg`` away.

Decision, per frame, in this order:

1. The velocity (the nose). A solved nose that points against V (the solver's
   BODY_AXIS_FLIPPED test, 100% precision) is turned to the head/tail branch.
   The four keypoints fix the body axis up to this 180 deg turn; the velocity
   resolves it.
2. The hypothetical fin (the roll). With the nose settled, the roll mirror is
   resolved from the 3D solution alone: each branch's hypothetical vertical
   stabilizer is the aircraft up-vector cross(right wing - left wing,
   nose - tail) -- the third column of ``body_rotation``, from the four
   keypoints, no fin keypoint. The branch whose fin points toward CAMERA-UP
   (-Y) is chosen (``fin_up_score``), when it beats the next by
   ``fin_min_up_gap`` and its fin is clearly up. This is the "upright" prior:
   an aircraft flies with its stabilizer toward the sky, so the branch with the
   fin down is the knife-edge inverted solve. (An aircraft that truly flies
   inverted would be mis-corrected -- out of scope; the trajectories here stay
   within ~13 deg of camera-up.) The mirror and the head/tail turn both reverse
   the up-vector, so the two roll branches are cleanly separated (~+/-1).
3. Otherwise the frame is UNDECIDED: it keeps the solver's solution and gets
   no block (``undecided_idx``). This happens only when there is no distinct
   mirror branch to switch to (e.g. a knife-edge solve whose span collapsed);
   Rigid Refit, with a causal span, gives it a mirror and the up check decides
   it there.

A switched frame gets its chosen branch's pose-only solution (its own size)
as its new Computed solution, with the Computed 2D / Results refreshed. All
other frames keep their solve untouched. A switched hard-rejected frame is
ACCEPTED when the flip was the cause of its rejection: every hard reason is
one a branch switch WITH AN UNCHANGED SIZE can cure (FIX_FLIP_CURABLE:
BODY_AXIS_FLIPPED, FIT_INCONSISTENT) and the corrected pose passes the
solver's checks (nose along V, the chi-square test, the size within the
bounds). Its size stays unusable, its position and rotation feed the
trajectory filter. Size rejections (BOUND_ACTIVE, L2_RANGE_NOT_MET,
NONPHYSICAL) stay -- the frame's own size is the bad part, so a switch cannot
cure them; Rigid Refit (``rigid_refit``, a causal size) may, afterwards.
Every other rejected frame stays rejected -- the fix only repairs its
displayed (and saved) Computed pose.

Run it after Solve by Frame, before Rigid Refit and Filter All (Solve Full runs
the four in that order). Re-running it is idempotent: it always restarts from
the solver's own output, kept in
``doc["Flip_fix"]["solved_P"]`` for switched frames (and its verdict in
``["solved_rejection"]`` for un-rejected ones). A re-solve clears
``doc["Flip_fix"]``.

Evidence (TEST4, 7121 frames): the up check leaves no frame inverted -- it
flips the knife-edge frames the solver settled with the fin down (50 roll
mirrors on the 6 px / 4 deg run) and leaves the correctly-solved frames alone
(the earlier observed-fin rule wrongly flipped one upright frame whose tail
keypoint was a gross outlier). A knife-edge frame whose own span collapsed has
no distinct mirror at that size, so FixFlip leaves it undecided; Rigid Refit,
with the rigid span, gives it a mirror and the up check decides it there. For
the whole pipeline see docs/log_changes.md.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

import aircraft_io as aio
import main as algo                 # also puts docs/ on sys.path
import reconstruction_utils as ru
import joint_solver as js           # noqa: E402  (docs/joint_solver.py)

# Branch-selection constants (not user parameters).
FLIP_PARAMS = {
    "min_branch_sep_deg": 30.0, # a mirror fit closer than this is no alternative
    "fin_min_up_gap": 0.3,      # the up branch wins only if it beats the next by this
    "unreject": True,           # accept a fixed rejected frame whose rejection was the flip
}

# Hard rejection reasons a wrong branch / free size can cause: the inverted /
# head-tail pose misfits the data (FIT_INCONSISTENT), drives the size to a
# bound (BOUND_ACTIVE, L2_RANGE_NOT_MET, NONPHYSICAL) or points the nose
# against V (BODY_AXIS_FLIPPED). The others (SOLVER_FAILED, UNDERDETERMINED,
# ILL_CONDITIONED, a dataset DROPPED, ...) are not. Rigid Refit, which
# replaces the size, may cure all of these.
FLIP_CURABLE = ("BODY_AXIS_FLIPPED", "BOUND_ACTIVE", "L2_RANGE_NOT_MET",
                "NONPHYSICAL", "FIT_INCONSISTENT")
# FixFlip keeps the frame's own size, so it cures only the reasons that are
# not about the size.
FIX_FLIP_CURABLE = ("BODY_AXIS_FLIPPED", "FIT_INCONSISTENT")


# --------------------------------------------------------------------------- #
# Small geometry helpers
# --------------------------------------------------------------------------- #
def _points(doc, variant="Computed"):
    """(4,3) keypoints P1_tail, P2_nose, P3_left, P4_right, or None."""
    c3 = doc["Coordinates_3D"]
    out = []
    for k in aio.KEYPOINTS_3D:
        e = (c3.get(k) or {}).get(variant)
        if e is None:
            return None
        out.append([e["X"], e["Y"], e["Z"]])
    return np.array(out, dtype=float)


def body_rotation(P):
    """Rotation with columns (right wing, nose, up) of a keypoint set, or None."""
    P = np.asarray(P, float)
    y = P[1] - P[0]
    x = P[3] - P[2]
    ny = np.linalg.norm(y)
    if ny < 1e-12:
        return None
    y = y / ny
    x = x - (x @ y) * y
    nx = np.linalg.norm(x)
    if nx < 1e-12:
        return None
    x = x / nx
    return np.c_[x, y, np.cross(x, y)]


def rotation_angle_deg(A, B):
    """Geodesic angle between two rotation matrices, degrees."""
    c = (np.trace(np.asarray(A).T @ np.asarray(B)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _shape(P):
    """(body length, wing span, wings' crossing 0=tail..1=nose) of a keypoint set."""
    body = P[1] - P[0]
    bb = float(body @ body)
    cross = float((0.5 * (P[2] + P[3]) - P[0]) @ body / bb) if bb > 0 else 0.5
    return (float(np.sqrt(bb)), float(np.linalg.norm(P[3] - P[2])),
            min(1.0, max(0.0, cross)))


# --------------------------------------------------------------------------- #
# Frames, geometry and the per-frame branch fits
# --------------------------------------------------------------------------- #
def solved_points(doc):
    """The solver's own solution of a frame: the pre-FixFlip one if FixFlip
    switched it, else the current Computed keypoints (None if unsolved)."""
    ff = doc.get("Flip_fix") or {}
    if ff.get("switched") and ff.get("solved_P") is not None:
        return np.asarray(ff["solved_P"], dtype=float)
    return _points(doc)


def solved_rejection(doc):
    """The solver's own Rejection verdict of a frame: the pre-FixFlip one if
    FixFlip un-rejected it, else the current ``doc["Rejection"]``."""
    ff = doc.get("Flip_fix") or {}
    if ff.get("unrejected"):
        return ff.get("solved_rejection")
    return doc.get("Rejection")


def chain_indices(docs):
    """Solver-accepted frames with a full Computed solution.

    These are exactly the frames the trajectory filter measures. The solver's
    own verdict counts (``solved_rejection``), so a frame an earlier FixFlip
    un-rejected is still listed under ``rejected_indices``: re-running is
    idempotent.
    """
    idx = []
    for i, d in enumerate(docs):
        if (solved_rejection(d) or {}).get("reject"):
            continue
        P = solved_points(d)
        if P is not None and body_rotation(P) is not None:
            idx.append(i)
    return idx


def rejected_indices(docs):
    """Hard-rejected frames (by the solver's own verdict) that still carry a
    full Computed solution.

    FixFlip corrects their flip too (the GUI shows these solutions). Their
    rejection verdict is kept -- so the trajectory filter still ignores them
    -- unless the flip was its cause (see ``unreject_check``).
    """
    idx = []
    for i, d in enumerate(docs):
        if not (solved_rejection(d) or {}).get("reject"):
            continue
        P = solved_points(d)
        if P is not None and body_rotation(P) is not None:
            idx.append(i)
    return idx


def frame_geometry(doc):
    """The frame's own solved size {"L1", "L2", "alpha"} (from the solver's
    keypoints, ``solved_points``), or None when it has no full solution or a
    degenerate size. FixFlip holds it fixed in the frame's branch fits."""
    P = solved_points(doc)
    if P is None:
        return None
    g = dict(zip(("L1", "L2", "alpha"), _shape(P)))
    if not (np.isfinite(list(g.values())).all() and g["L1"] > 1e-6
            and g["L2"] > 1e-6):
        return None
    return g


def solver_inputs(doc):
    """The joint-solver inputs a frame was solved from (normalised units).

    Returns dict(uv (4,2), V unit (3,), D, s_uv, s_V, w (4,), ref), rebuilt from
    the frame's Algorithm_parameters exactly as ``main.solve_document`` does.
    """
    p = algo.algo_params(doc)
    src = "Noisy_GT" if p["input_noisy"] else "GT"
    fx, fy, cx, cy = aio.camera_intrinsics(doc["Camera_parameters"])
    c2 = doc["Coordinates_2D"]
    kp = np.array([[c2[k][src]["u"], c2[k][src]["v"]]
                   for k in aio.KEYPOINTS_2D], dtype=float)
    uv = np.c_[(kp[:, 0] - cx) / fx, (kp[:, 1] - cy) / fx]   # solve_joint uses f = fx
    vslot = ("Computed" if p["velocity_source"] == "corrected_by_2D_vel_vec"
             else src)
    Vd = doc["Velocity_vector_3D"].get(vslot) or doc["Velocity_vector_3D"][src]
    V = np.array([Vd["V_x"], Vd["V_y"], Vd["V_z"]], dtype=float)
    V = V / np.linalg.norm(V)
    wd = doc.get("Weights")
    w = (np.maximum([float(wd[k]) for k in aio.KEYPOINTS_2D], 1e-3)
         if wd else np.ones(4))
    return {"uv": uv, "V": V, "D": float(doc["Range_meters"][src]),
            "s_uv": p["sigma_px"] / fx, "s_V": np.deg2rad(p["sigma_V_deg"]),
            "w": np.asarray(w, dtype=float),
            "ref": algo.range_reference(doc, p)}


def _rotvec_matrix(rx, ry, rz):
    """Rodrigues: the rotation matrix of a rotation vector (= scipy's
    ``Rotation.from_rotvec(...).as_matrix()``), scalar arithmetic for speed."""
    th = np.sqrt(rx * rx + ry * ry + rz * rz)
    if th < 1e-12:
        return np.array([[1.0, -rz, ry], [rz, 1.0, -rx], [-ry, rx, 1.0]])
    x, y, z = rx / th, ry / th, rz / th
    c, s = np.cos(th), np.sin(th)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def pose_residuals(inp, geom):
    """Residual function f(x), x = [rotvec(3), u_ref, v_ref], of the pose-only
    problem: ``joint_solver._residuals`` with L1 / L2 / alpha held at ``geom``.

    Specialised (local points precomputed, no scipy Rotation) because FixFlip
    runs two such fits on every frame; it returns exactly the same values.
    """
    uv, V, D = inp["uv"], inp["V"], inp["D"]
    Pl = js._local_points(geom["L1"], geom["L2"], geom["alpha"], inp["ref"])
    wq = (inp["w"] / inp["s_uv"])[:, None]
    V0, V1, V2 = V
    inv_sV = 1.0 / inp["s_V"]
    bad = np.full(11, 1e6)

    def f(x):
        R = _rotvec_matrix(x[0], x[1], x[2])
        n = D / np.sqrt(x[3] * x[3] + x[4] * x[4] + 1.0)
        P = Pl @ R.T
        P[:, 0] += n * x[3]
        P[:, 1] += n * x[4]
        P[:, 2] += n
        if (P[:, 2] <= 0).any():                  # behind the camera
            return bad
        out = np.empty(11)
        out[:8] = ((P[:, :2] / P[:, 2:3] - uv) * wq).ravel()
        y0, y1, y2 = R[0, 1], R[1, 1], R[2, 1]
        out[8] = (y1 * V2 - y2 * V1) * inv_sV
        out[9] = (y2 * V0 - y0 * V2) * inv_sV
        out[10] = (y0 * V1 - y1 * V0) * inv_sV
        return out
    return f


def pose_fit(inp, geom, R0):
    """Pose-only weighted fit with the geometry held fixed.

    Free: rotation (seeded at ``R0``) and the bearing of the range reference
    point; |t| = D exactly. Returns (P (4,3), chi2), with chi2 the weighted
    sum of squares of the ``joint_solver`` residuals.
    """
    uv, ref = inp["uv"], inp["ref"]
    al = geom["alpha"]
    uv_ref = (0.5 * (uv[0] + uv[1]) if ref == "body_center"
              else uv[0] + al * (uv[1] - uv[0]))
    x0 = np.r_[Rot.from_matrix(R0).as_rotvec(), uv_ref]
    sol = least_squares(pose_residuals(inp, geom), x0, method="lm",
                        x_scale="jac")
    return _pose_points(sol.x, inp, geom), float(2.0 * sol.cost)


def _pose_points(x, inp, geom):
    """(4,3) keypoints of the pose x = [rotvec(3), u_ref, v_ref] (|t| = range)
    with the geometry ``geom``."""
    D = inp["D"]
    L1, L2, al = geom["L1"], geom["L2"], geom["alpha"]
    th = np.r_[x[:5], np.log(L1 / D), np.log(L1 / L2), al]
    R, t, _, _, _ = js._unpack(th, D)
    return js._local_points(L1, L2, al, inp["ref"]) @ R.T + t


def branch_fits(doc, geom, min_sep_deg=FLIP_PARAMS["min_branch_sep_deg"],
                P=None):
    """The frame's branches: [(P, chi2, R, kind)] -- the seed's own one
    first (kind "solved"), then the genuinely different alternatives.

    Fits with the geometry ``geom`` held fixed (FixFlip: the frame's own,
    ``frame_geometry``; Rigid Refit: its causal size) are run from the seed
    keypoints ``P`` (default: the solver's own, ``solved_points``) and from
    its alternatives: its ``ru.upright_mirror`` ("mirror": the knife-edge
    roll ambiguity) and, when the seed's nose points against the velocity
    (BODY_AXIS_FLIPPED: the nose-on head/tail ambiguity, invisible to the
    cross-product velocity residual), its 180 deg turn about the wing axis
    ("head_tail": wingtips stay, the nose turns to V). The fit nearest the
    seed's attitude is the "keep" branch (index 0); an alternative is kept
    only if it converges more than ``min_sep_deg`` from the seed and from
    every kept branch.
    """
    P = solved_points(doc) if P is None else np.asarray(P, dtype=float)
    R_sol = body_rotation(P)
    inp = solver_inputs(doc)
    seeds = [("solved", R_sol)]
    mirror = ru.upright_mirror(*P)
    if mirror is not None:
        R_m = body_rotation(np.array([P[0], P[1], mirror[0], mirror[1]]))
        if R_m is not None:
            seeds.append(("mirror", R_m))
    if R_sol[:, 1] @ inp["V"] <= 0:
        seeds.append(("head_tail", R_sol * np.array([1.0, -1.0, -1.0])))
    fits = []
    for kind, R0 in seeds:
        Pf, c = pose_fit(inp, geom, R0)
        Rf = body_rotation(Pf)
        if Rf is not None and np.isfinite(c):
            fits.append((Pf, c, Rf, kind))
    if not fits:
        return []
    fits.sort(key=lambda f: rotation_angle_deg(f[2], R_sol))
    out = [(*fits[0][:3], "solved")]
    for f in fits[1:]:
        if rotation_angle_deg(f[2], R_sol) > min_sep_deg and \
                all(rotation_angle_deg(f[2], o[2]) > min_sep_deg for o in out):
            out.append(f)
    return out


# --------------------------------------------------------------------------- #
# Per-frame decision from the hypothetical fin (which way it points vs camera-up)
# --------------------------------------------------------------------------- #
def fin_up_score(P):
    """Camera-up (-Y) alignment of pose ``P``'s hypothetical vertical
    stabilizer, from the four keypoints alone.

    The fin is the aircraft up-vector cross(right wing - left wing,
    nose - tail) -- the third column of ``body_rotation`` (right-handed Y-down
    camera frame). Returns its camera-up component: +1 the fin points to
    camera-up (upright), -1 inverted; None when degenerate.
    ``P`` = (tail, nose, left wing, right wing).
    """
    R = body_rotation(P)
    return None if R is None else float(-R[1, 2])   # camera Y is down


def fin_choice(doc, branches, params=None):
    """Pick frame ``doc``'s branch by which way its hypothetical fin points.

    Stateless and per frame: each branch's fin (``fin_up_score``, from its four
    keypoints -- no fin keypoint, no other frame) is scored by how much it
    points toward camera-up, and the branch pointing up is chosen (an upright
    aircraft flies with its stabilizer toward the sky). ``doc`` is unused; kept
    for the call signature shared with Rigid Refit.

    Returns (choice, up): ``up[k]`` is branch k's camera-up fin alignment in
    [-1, 1]; ``choice`` is the branch whose fin points up, or None (undecided)
    when no branch's fin clearly points up or the best does not beat the next
    by ``fin_min_up_gap``.
    """
    p = dict(FLIP_PARAMS)
    p.update(params or {})
    if not branches:
        return None, None
    up = [(-1.0 if (s := fin_up_score(b[0])) is None else s) for b in branches]
    order = np.argsort(up)[::-1]
    best = int(order[0])
    if up[best] <= 0.0:                      # even the best branch's fin is down
        return None, up
    if len(up) > 1 and up[best] - up[order[1]] < p["fin_min_up_gap"]:
        return None, up
    return best, up


def unreject_check(doc, P, chi2, geom, rej=None, curable=FLIP_CURABLE):
    """May a hard-rejected frame, switched to the pose ``P`` (fit chi2
    ``chi2`` with the geometry ``geom`` held fixed), be accepted?

    Only when every hard reason of its verdict ``rej`` (default: the solver's
    own, ``solved_rejection``) is in ``curable`` (default ``FLIP_CURABLE``,
    Rigid Refit's; FixFlip passes ``FIX_FLIP_CURABLE``) and the corrected pose passes the solver's own checks
    with the frame's algorithm parameters: the nose along V (axis_dot > 0),
    the chi-square test at ``p_value`` (pose-only dof: 2 per counted keypoint
    + 2 for V - 5 unknowns), and ``geom`` inside the size / ratio / alpha /
    plausible bounds. Returns (ok, {"axis_dot", "chi2", "dof",
    "chi2_threshold", "geometry_ok", "curable"}).
    Shared with Rigid Refit (``rigid_refit``).
    """
    rej = (solved_rejection(doc) if rej is None else rej) or {}
    hard = list(rej.get("hard_reasons") or [])
    p = algo.algo_params(doc)
    inp = solver_inputs(doc)
    R = body_rotation(P)
    axis_dot = float(R[:, 1] @ inp["V"]) if R is not None else -1.0
    dof = int(2 * np.sum(inp["w"] > js._W_COUNT) + 2 - 5)
    thr = float(js._chi2.ppf(1.0 - p["p_value"], dof)) if dof > 0 else None
    L1, L2, al = geom["L1"], geom["L2"], geom["alpha"]

    def _within(x, lo, hi):         # a box binds only with both ends set,
        return (lo is None or hi is None    # as in main.solve_document
                or lo - 1e-9 <= x <= hi + 1e-9)

    geom_ok = (_within(L1, p["L1_min"], p["L1_max"])
               and _within(L2, p["L2_min"], p["L2_max"])
               and _within(al, p["alpha_min"], p["alpha_max"])
               and (p["ratio_max"] is None
                    or max(L1 / L2, L2 / L1) <= p["ratio_max"] + 1e-9)
               and all(_within(x, p["plausible_L_min"], p["plausible_L_max"])
                       for x in (L1, L2)))
    cured = bool(hard) and all(h in curable for h in hard)
    ok = (cured and axis_dot > 0 and thr is not None and chi2 <= thr
          and geom_ok)
    return ok, {"axis_dot": axis_dot, "chi2": float(chi2), "dof": dof,
                "chi2_threshold": thr, "geometry_ok": bool(geom_ok),
                "curable": cured}


# --------------------------------------------------------------------------- #
# The FixFlip step
# --------------------------------------------------------------------------- #
def _params(params):
    """FLIP_PARAMS with the known keys of ``params`` applied (unknown keys,
    e.g. the retired temporal ones of an old saved run, are ignored)."""
    p = dict(FLIP_PARAMS)
    p.update({k: v for k, v in (params or {}).items() if k in FLIP_PARAMS})
    return p


def fix_frame(doc, params=None):
    """Run FixFlip on ONE frame, from that frame alone (``doc`` mutated).

    Returns None when the frame has no solution to decide on (any earlier
    FixFlip result is cleared), "undecided" when neither its fin nor its
    velocity decides the branch (it keeps the solver's solution, no block),
    else its ``doc["Flip_fix"]`` block (see ``fix_flips``). An earlier Rigid
    Refit of the frame is undone first.
    """
    import rigid_refit as rr        # lazy: rigid_refit imports this module
    rr.undo_refit(doc)
    p = _params(params)
    P = solved_points(doc)
    geom = frame_geometry(doc)
    if P is None or body_rotation(P) is None or geom is None:
        _clear(doc)
        return None
    try:
        branches = branch_fits(doc, geom, p["min_branch_sep_deg"])
    except (ValueError, np.linalg.LinAlgError):
        branches = []
    if not branches:
        _clear(doc)
        return None
    kinds = [b[3] for b in branches]
    # 1. the nose (velocity): a solved nose against V is turned to the head/tail
    #    branch (the solver's BODY_AXIS_FLIPPED test, 100% precision).
    if ("head_tail" in kinds
            and body_rotation(P)[:, 1] @ solver_inputs(doc)["V"] <= 0):
        choice, cos, decided_by = kinds.index("head_tail"), None, "velocity"
    else:
        # 2. the roll: the branch whose hypothetical fin points to camera-up.
        choice, cos = fin_choice(doc, branches, p)
        decided_by = "fin"
    if choice is None:
        _clear(doc)
        return "undecided"
    rejected = bool((solved_rejection(doc) or {}).get("reject"))
    _apply(doc, branches, choice, geom, rejected, decided_by, cos,
           p["unreject"])
    return doc["Flip_fix"]


def fix_flips(docs, params=None, progress=None):
    """Run FixFlip on every frame of a solved scenario, each on its own
    (``fix_frame``; ``docs`` mutated in place).

    ``params`` overrides of ``FLIP_PARAMS``, ``progress(k, n)`` an optional
    callback per frame. No frame looks at any other. Every frame with a
    solution (accepted or hard-rejected) is decided by its velocity (a nose
    against V is turned to the head/tail branch), else by which way its
    hypothetical fin points (``fin_choice``: the branch whose fin points toward
    camera-up); otherwise it is undecided and keeps its solve (no block).
    Writes ``doc["Flip_fix"]`` on each decided frame: {"switched", "branch"
    ("solved" / "mirror" / "head_tail"), "decided_by" ("fin" / "velocity"),
    "fin_cos" ({branch: camera-up fin alignment} or None, for a velocity
    decision), "fin_agrees" (the chosen branch's fin points up; None for a
    velocity decision), "rejected" (True: hard-rejected by the solver),
    "chi2_solved", "chi2_mirror" / "chi2_head_tail" (None without that
    alternative), "geometry" (the frame's own size, held fixed in the branch
    fits), and "solved_P" (the solver's own keypoints) when switched}.
    A switched frame's Computed 3D / 2D / Results become the chosen branch.
    A switched hard-rejected frame is accepted ("unrejected": True) when the
    flip was the cause of its rejection (``unreject_check`` with
    ``FIX_FLIP_CURABLE``; ``params["unreject"]``): its Rejection becomes an
    accept -- soft reasons kept, ``flip_fix_cleared`` lists the cleared hard
    reasons, usable position and rotation (unless ROLL_UNOBSERVABLE) but not
    L1 / L2 / alpha -- and the solver's own verdict is kept in the block
    ("solved_rejection"). The block also records "unreject" (the check's
    numbers) for every switched rejected frame. Any other frame's Rejection
    is the solver's.

    Returns {"n_chain", "n_rejected", "n_switched", "n_switched_rejected",
    "n_unrejected", "n_fin", "n_velocity" (frames decided by their fin / by
    their velocity), "n_undecided", "switched_idx" (accepted and rejected),
    "unrejected_idx", "undecided_idx", "fin_conflict_idx" (frames whose
    chosen branch's fin still points down), "params"}.

    An earlier Rigid Refit (``rigid_refit``) is undone first: FixFlip
    decides from the solver's own solutions, so run Rigid Refit again
    afterwards.
    """
    import rigid_refit as rr        # lazy: rigid_refit imports this module
    rr.undo_scenario(docs)
    p = _params(params)
    idx = chain_indices(docs)
    rej = rejected_indices(docs)
    summary = {"n_chain": len(idx), "n_rejected": len(rej), "n_switched": 0,
               "n_switched_rejected": 0, "n_unrejected": 0, "n_fin": 0,
               "n_velocity": 0, "n_undecided": 0, "switched_idx": [],
               "unrejected_idx": [], "undecided_idx": [],
               "fin_conflict_idx": [], "params": p}
    todo = set(idx) | set(rej)
    n_fit = len(todo)
    k = 0
    for i, d in enumerate(docs):
        if i not in todo:
            _clear(d)
            continue
        b = fix_frame(d, p)
        k += 1
        if progress is not None:
            progress(k, n_fit)
        if b == "undecided":
            summary["undecided_idx"].append(i)
            continue
        if b is None:
            continue
        summary["n_fin"] += b["decided_by"] == "fin"
        summary["n_velocity"] += b["decided_by"] == "velocity"
        if b["switched"]:
            summary["switched_idx"].append(i)
            summary["n_switched_rejected"] += b["rejected"]
        if b["unrejected"]:
            summary["unrejected_idx"].append(i)
        if b["fin_agrees"] is False:
            summary["fin_conflict_idx"].append(i)
    summary["n_switched"] = len(summary["switched_idx"])
    summary["n_unrejected"] = len(summary["unrejected_idx"])
    summary["n_undecided"] = len(summary["undecided_idx"])
    return summary


def _apply(d, branches, s, geom, rejected, decided_by="fin", cos=None,
           unreject=True):
    """Write frame ``d``'s FixFlip result (branch ``s`` of ``branches``);
    returns True when the frame is switched to an alternative branch."""
    P_solved = solved_points(d)
    rej_solved = solved_rejection(d)
    chi2 = {b[3]: b[1] for b in branches[1:]}
    block = {"switched": s > 0,
             "branch": branches[s][3],
             "decided_by": decided_by,
             "fin_cos": (None if cos is None else
                         {b[3]: float(c) for b, c in zip(branches, cos)}),
             "fin_agrees": None if cos is None else bool(cos[s] > 0.0),
             "rejected": bool(rejected),
             "chi2_solved": branches[0][1],
             "chi2_mirror": chi2.get("mirror"),
             "chi2_head_tail": chi2.get("head_tail"),
             "geometry": dict(geom)}
    was_switched = bool((d.get("Flip_fix") or {}).get("switched"))
    if s > 0:
        block["solved_P"] = P_solved.tolist()
        algo.store_computed(d, branches[s][0])
    elif was_switched:
        algo.store_computed(d, P_solved)        # undo an earlier switch
    d["Rejection"] = rej_solved                 # the solver's (undo an un-reject)
    if rejected and s > 0:
        ok, chk = unreject_check(d, branches[s][0], branches[s][1], geom,
                                 rej=rej_solved, curable=FIX_FLIP_CURABLE)
        block["unreject"] = chk
        if unreject and ok:
            block["unrejected"] = True
            block["solved_rejection"] = rej_solved
            d["Rejection"] = _accepted(rej_solved, chk)
    block.setdefault("unrejected", False)
    d["Flip_fix"] = block
    return s > 0


def _accepted(rej, chk, cleared_key="flip_fix_cleared"):
    """The accept verdict of an un-rejected frame (see ``fix_flips``); the
    cleared hard reasons are listed under ``cleared_key``."""
    soft = list(rej.get("soft_reasons") or [])
    return dict(rej, reject=False, reasons=soft, hard_reasons=[],
                soft_reasons=soft,
                usable={"L1": False, "L2": False, "alpha": False,
                        "rotation": "ROLL_UNOBSERVABLE" not in soft,
                        "position": True},
                axis_dot=chk["axis_dot"], cost=chk["chi2"], dof=chk["dof"],
                at_bound=False,
                **{cleared_key: list(rej.get("hard_reasons") or [])})


def _clear(d):
    """No branch decision for frame ``d``: restore its solve and the solver's
    verdict, drop the block."""
    if (d.get("Flip_fix") or {}).get("switched"):
        algo.store_computed(d, solved_points(d))
    if (d.get("Flip_fix") or {}).get("unrejected"):
        d["Rejection"] = solved_rejection(d)
    if "Flip_fix" in d:
        d["Flip_fix"] = None
