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

1. The observed fin (primary). When the frame carries a 2D ``tail_top``
   keypoint (``doc["Tail_top_2D"]``, the fin tip; TEST4-style scenarios), each
   branch predicts which way the fin points in the image: the up-vector
   cross(right wing - left wing, nose - tail) projected at the tail. The
   flipped branches predict it reversed (the mirror and the head/tail turn
   both negate the up-vector's image direction). The branch whose prediction
   best matches the observed tail -> tail_top pixel vector is chosen, when the
   fin is at least ``fin_min_px`` long and the best cosine beats the next by
   ``fin_min_cos_gap``. There is no "upright" prior: the fin is an
   observation, so an aircraft that really flies inverted (fin observed
   pointing down) stays inverted. It is exactly at knife-edge, where the four
   keypoints cannot tell the branches apart, that the fin lies in the image
   plane and is most visible.
   Free-span fin fit (fallback, ``fin_fit``). When every branch's fin points
   AGAINST the observed one and the solver flagged the frame's span as
   unmeasured (its ``usable.L2`` is False: L2_UNOBSERVABLE, or rejected), the
   held size is itself the problem: at knife-edge the solve can collapse the
   span (TEST4: 3.5 m for a 20 m aircraft) and at that size the four keypoints
   allow ONE pose, fin down -- there is no mirror to switch to. ``fin_fit``
   then refits the pose with L2 FREE (log-bounded by L2_min/max,
   plausible_L_min/max and ratio_max; L1 and alpha held) and the fin angle as
   one more residual, weighted like a keypoint of the fin's length, from 8
   roll seeds about the body axis. It is taken (branch ``"fin_fit"``) when its
   fin agrees (cosine > 0, beating the best held-size branch by
   ``fin_min_cos_gap``) and its chi-square passes the frame's own threshold.
   It only turns the fin the observed way; the image fin fixes the sign of
   the up-vector, not the roll angle, so the pose can stay tens of degrees
   off and its span stays unusable -- the true roll needs the true span
   (Rigid Refit). The frame keeps the solver's Rejection (no un-rejection).
   A frame whose span WAS measured never gets a fin fit: a fin against a
   well-observed pose is more likely mislabelled.
2. The velocity. Without a usable fin, a solved nose that points against V
   (the solver's BODY_AXIS_FLIPPED test, 100% precision) is turned to the
   head/tail branch.
3. Otherwise the frame is UNDECIDED: it keeps the solver's solution and gets
   no block (``undecided_idx``). Without a fin nothing in a single frame tells
   the knife-edge roll mirror apart.

A switched frame gets its chosen branch's pose-only solution (its own size;
for ``"fin_fit"`` the fitted span) as its new Computed solution, with the
Computed 2D / Results refreshed. All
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

Evidence (TEST4, 7121 frames, 2D noise only, 0.75 / 1.5 / 4 px): the fin
decides every frame and leaves none inverted (6+2, 9+3 and 23+14
accepted+rejected inverted frames before). A knife-edge frame whose own span
collapsed (~3 m) has no distinct mirror at that size; its fin contradicts the
held-size solve. On the 3.375 px / 3 deg run (frames 4901 / 4904, 1-based)
the free-span fin fit turns the fin up (rotation error 84.5 / 99.9 ->
31.1 / 31.4 deg, L2 3.5 -> 5.0 m) and no frame is left with a fin conflict;
Rigid Refit, with the rigid span, then brings them to 1.3 / 2.0 deg. With
``fin_fit`` off the frames are reported in ``fin_conflict_idx`` and Rigid
Refit's fin picks the branch instead (same final result). For the whole
pipeline see docs/log_changes.md.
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
    "fin_min_px": 5.0,          # shorter observed fins (tail -> tail_top) are ignored
    "fin_min_cos_gap": 0.5,     # the fin decides only if its best branch wins by this
    "unreject": True,           # accept a fixed rejected frame whose rejection was the flip
    "fin_fit": True,            # fin against every branch, span unmeasured: free-span fin fit
}
# Roll seeds (about the body axis) of the free-span fin fit.
FIN_FIT_SEEDS_DEG = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)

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
# Per-frame decision from the observed fin (tail -> tail_top)
# --------------------------------------------------------------------------- #
def fin_observation(doc):
    """The observed tail -> tail_top pixel vector (same 2D source the frame was
    solved from), or None when the frame carries no fin keypoint."""
    blk = doc.get("Tail_top_2D")
    if not blk:
        return None
    src = "Noisy_GT" if algo.algo_params(doc)["input_noisy"] else "GT"
    top = blk.get(src)
    tail = (doc["Coordinates_2D"].get("p1_tail") or {}).get(src)
    if top is None or tail is None:
        return None
    return np.array([top["u"] - tail["u"], top["v"] - tail["v"]], dtype=float)


def fin_direction_px(doc, P):
    """Image direction (unit, pixels) of keypoints P's fin at the tail.

    The fin is the aircraft's up-vector cross(right wing - left wing,
    nose - tail) (viewer's right-handed Y-down camera frame), projected at the
    tail point; None when degenerate.
    """
    P = np.asarray(P, dtype=float)
    n = np.cross(P[3] - P[2], P[1] - P[0])
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return None
    h = 1e-3 * max(np.linalg.norm(P[0]), 1.0)
    fx, fy, cx, cy = aio.camera_intrinsics(doc["Camera_parameters"])
    d = (aio.project_pixel(P[0] + h * n / nn, fx, fy, cx, cy)
         - aio.project_pixel(P[0], fx, fy, cx, cy))
    nd = np.linalg.norm(d)
    return None if nd < 1e-12 else d / nd


def fin_choice(doc, branches, params=None):
    """Pick frame ``doc``'s branch from its observed fin alone.

    Returns (choice, cos): ``cos[k]`` is the cosine between branch k's
    predicted fin direction and the observed one (None without a usable
    observation); ``choice`` is the best branch, or None (undecided) when the
    fin is shorter than ``fin_min_px`` or the best branch does not beat the
    next by ``fin_min_cos_gap``.
    """
    p = dict(FLIP_PARAMS)
    p.update(params or {})
    o = fin_observation(doc)
    if o is None or not branches or np.linalg.norm(o) < p["fin_min_px"]:
        return None, None
    o = o / np.linalg.norm(o)
    cos = []
    for b in branches:
        f = fin_direction_px(doc, b[0])
        cos.append(0.0 if f is None else float(f @ o))
    order = np.argsort(cos)[::-1]
    if len(cos) > 1 and cos[order[0]] - cos[order[1]] < p["fin_min_cos_gap"]:
        return None, cos
    return int(order[0]), cos


def span_unmeasured(doc):
    """True when the solver's own verdict says the frame did not measure its
    span (``Rejection.usable["L2"]`` False: L2_UNOBSERVABLE, or a hard
    rejection). A frame without a verdict (non-joint methods) counts as
    measured."""
    u = (solved_rejection(doc) or {}).get("usable")
    return u is not None and u.get("L2") is False


def _span_bounds(p, L1):
    """(lo, hi) of the span L2 at body length ``L1`` under the algorithm
    parameters ``p``: the L2 and plausible boxes (each binding only with both
    ends set, as in ``main.solve_document``) and ``ratio_max``."""
    lo, hi = [], []
    for a, b in (("L2_min", "L2_max"), ("plausible_L_min", "plausible_L_max")):
        if p.get(a) is not None and p.get(b) is not None:
            lo.append(float(p[a]))
            hi.append(float(p[b]))
    if p.get("ratio_max") is not None:
        lo.append(L1 / p["ratio_max"])
        hi.append(L1 * p["ratio_max"])
    return (max(lo) if lo else 1e-2 * L1), (min(hi) if hi else 1e2 * L1)


def fin_fit(doc, geom, P=None):
    """Free-span pose fit of frame ``doc`` that also fits its observed fin.

    FixFlip's fallback (``fix_frame``) for a frame whose fin contradicts every
    own-size branch while its span was not measured (``span_unmeasured``):
    a knife-edge solve whose span collapsed has a single own-size pose, with
    the fin on the wrong side. Free: rotation, the bearing of the range
    reference point (|t| = range) and the span L2, within the frame's size
    bounds (``_span_bounds``); L1 and alpha stay at ``geom`` (the frame's
    own). Residuals: the ``joint_solver`` ones (``pose_residuals``) plus the
    angle between the predicted fin image direction (``fin_direction_px``)
    and the observed tail -> tail_top vector, with std sqrt(2) sigma_px /
    |fin| (two noisy pixels; the frame's ``sigma_px``). Seeded from ``P``
    (default: the solver's solution) rolled about its body axis by each of
    ``FIN_FIT_SEEDS_DEG``; the lowest chi2 wins. Uses the frame alone.

    Returns (P (4,3), chi2, info {"L2", "chi2", "dof", "chi2_threshold",
    "fin_cos"}) -- dof = 2 per counted keypoint + 2 (V) + 1 (fin) - 6
    unknowns, ``chi2_threshold`` the frame's chi-square test at its
    ``p_value`` (None when dof <= 0), ``fin_cos`` the fitted pose's fin
    cosine -- or None without an observed fin or when every fit fails.
    """
    o = fin_observation(doc)
    on = None if o is None else float(np.linalg.norm(o))
    if not on:
        return None
    o = o / on
    P = solved_points(doc) if P is None else np.asarray(P, dtype=float)
    R_sol = body_rotation(P)
    if R_sol is None:
        return None
    p = algo.algo_params(doc)
    inp = solver_inputs(doc)
    L1, al = geom["L1"], geom["alpha"]
    lo, hi = _span_bounds(p, L1)
    if not 0.0 < lo < hi:
        return None
    inv_s = on / (np.sqrt(2.0) * p["sigma_px"])
    bad = np.full(12, 1e6)

    def f(x):
        g = {"L1": L1, "L2": float(np.exp(x[5])), "alpha": al}
        r = pose_residuals(inp, g)(x[:5])
        if np.all(r == 1e6):                    # behind the camera
            return bad
        fd = fin_direction_px(doc, _pose_points(x, inp, g))
        if fd is None:
            return bad
        ang = np.arctan2(fd[0] * o[1] - fd[1] * o[0], fd @ o)
        return np.r_[r, ang * inv_s]

    uv = inp["uv"]
    uv_ref = (0.5 * (uv[0] + uv[1]) if inp["ref"] == "body_center"
              else uv[0] + al * (uv[1] - uv[0]))
    x_lo = np.r_[np.full(5, -np.inf), np.log(lo)]
    x_hi = np.r_[np.full(5, np.inf), np.log(hi)]
    l2_0 = np.log(np.clip(geom["L2"], lo, hi))
    best = None
    for deg in FIN_FIT_SEEDS_DEG:
        R0 = R_sol @ Rot.from_euler("y", deg, degrees=True).as_matrix()
        x0 = np.r_[Rot.from_matrix(R0).as_rotvec(), uv_ref, l2_0]
        try:
            sol = least_squares(f, x0, bounds=(x_lo, x_hi), method="trf",
                                x_scale="jac")
        except (ValueError, np.linalg.LinAlgError):
            continue
        c = 2.0 * float(sol.cost)
        if np.isfinite(c) and c < 1e10 and (best is None or c < best[1]):
            best = (sol.x, c)
    if best is None:
        return None
    x, c = best
    g = {"L1": L1, "L2": float(np.exp(x[5])), "alpha": al}
    Pf = _pose_points(x, inp, g)
    fd = fin_direction_px(doc, Pf)
    dof = int(2 * np.sum(inp["w"] > js._W_COUNT) + 2 + 1 - 6)
    thr = float(js._chi2.ppf(1.0 - p["p_value"], dof)) if dof > 0 else None
    return Pf, c, {"L2": g["L2"], "chi2": c, "dof": dof,
                   "chi2_threshold": thr,
                   "fin_cos": 0.0 if fd is None else float(fd @ o)}


def fin_fit_ok(info, best_cos, params=None):
    """May the fin fit ``info`` (``fin_fit``) replace a frame whose best
    own-size branch has fin cosine ``best_cos``? Its fin must agree (cosine
    > 0) and beat ``best_cos`` by ``fin_min_cos_gap``, and its chi2 must pass
    the frame's chi-square test."""
    p = dict(FLIP_PARAMS)
    p.update(params or {})
    return (info["fin_cos"] > 0.0
            and info["fin_cos"] - best_cos >= p["fin_min_cos_gap"]
            and info["chi2_threshold"] is not None
            and info["chi2"] <= info["chi2_threshold"])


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
    choice, cos = fin_choice(doc, branches, p)
    decided_by = "fin"
    fin_info = None
    if (cos is not None and max(cos) <= 0.0 and p["fin_fit"]
            and span_unmeasured(doc)):
        # The fin contradicts every own-size branch and the span was not
        # measured: free the span and fit the fin too (``fin_fit``).
        try:
            fit = fin_fit(doc, geom, P)
        except (ValueError, np.linalg.LinAlgError):
            fit = None
        if fit is not None:
            fin_info = dict(fit[2], used=fin_fit_ok(fit[2], max(cos), p))
            if fin_info["used"]:
                branches = branches + [(fit[0], fit[1], body_rotation(fit[0]),
                                        "fin_fit")]
                cos = cos + [fin_info["fin_cos"]]
                choice = len(branches) - 1
    if choice is None:
        kinds = [b[3] for b in branches]
        R_sol = body_rotation(P)
        if "head_tail" in kinds and R_sol[:, 1] @ solver_inputs(doc)["V"] <= 0:
            choice, decided_by = kinds.index("head_tail"), "velocity"
    if choice is None:
        _clear(doc)
        return "undecided"
    rejected = bool((solved_rejection(doc) or {}).get("reject"))
    _apply(doc, branches, choice, geom, rejected, decided_by, cos,
           p["unreject"], fin_info)
    return doc["Flip_fix"]


def fix_flips(docs, params=None, progress=None):
    """Run FixFlip on every frame of a solved scenario, each on its own
    (``fix_frame``; ``docs`` mutated in place).

    ``params`` overrides of ``FLIP_PARAMS``, ``progress(k, n)`` an optional
    callback per frame. No frame looks at any other. Every frame with a
    solution (accepted or hard-rejected) is decided by its own observed fin
    when it has a usable one (``fin_choice``), else by its velocity (a nose
    against V is turned to the head/tail branch); otherwise it is undecided
    and keeps its solve (no block). Writes ``doc["Flip_fix"]`` on each
    decided frame: {"switched", "branch" ("solved" / "mirror" /
    "head_tail" / "fin_fit"), "decided_by" ("fin" / "velocity"), "fin_cos"
    ({branch: cosine} or None), "fin_agrees" (the chosen branch's fin
    matches the observed one; None without one), "rejected" (True:
    hard-rejected by the solver), "chi2_solved", "chi2_mirror" /
    "chi2_head_tail" / "chi2_fin_fit" (None without that alternative),
    "fin_fit" (the free-span fin fit's {"L2", "chi2", "dof",
    "chi2_threshold", "fin_cos", "used"} when one was tried, else None),
    "geometry" (the frame's own size, held fixed in the branch fits), and
    "solved_P" (the solver's own keypoints) when switched}.
    A switched frame's Computed 3D / 2D / Results become the chosen branch.
    When the fin contradicts every own-size branch of a frame whose span was
    not measured (``span_unmeasured``), the free-span fin fit (``fin_fit``)
    is the branch if ``fin_fit_ok`` (``params["fin_fit"]``); such a frame
    keeps the solver's Rejection (its span is a by-product of the fin, not a
    measurement).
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
    chosen branch still contradicts the observed fin), "n_fin_fit",
    "fin_fit_idx" (frames switched to the free-span fin fit), "params"}.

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
               "fin_conflict_idx": [], "n_fin_fit": 0, "fin_fit_idx": [],
               "params": p}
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
        if b["branch"] == "fin_fit":
            summary["fin_fit_idx"].append(i)
    summary["n_switched"] = len(summary["switched_idx"])
    summary["n_unrejected"] = len(summary["unrejected_idx"])
    summary["n_undecided"] = len(summary["undecided_idx"])
    summary["n_fin_fit"] = len(summary["fin_fit_idx"])
    return summary


def _apply(d, branches, s, geom, rejected, decided_by="fin", cos=None,
           unreject=True, fin_info=None):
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
             "chi2_fin_fit": chi2.get("fin_fit"),
             "fin_fit": None if fin_info is None else dict(fin_info),
             "geometry": dict(geom)}
    was_switched = bool((d.get("Flip_fix") or {}).get("switched"))
    if s > 0:
        block["solved_P"] = P_solved.tolist()
        algo.store_computed(d, branches[s][0])
    elif was_switched:
        algo.store_computed(d, P_solved)        # undo an earlier switch
    d["Rejection"] = rej_solved                 # the solver's (undo an un-reject)
    # A fin fit changed the (unmeasured) span: its frame keeps the solver's
    # verdict; Rigid Refit, with the causal size, may accept it.
    if rejected and s > 0 and branches[s][3] != "fin_fit":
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
