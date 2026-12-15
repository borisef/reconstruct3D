"""Rigid Refit: re-fit every frame's pose with the aircraft's rigid size.

The problem. At knife-edge (the wings near edge-on, ROLL_UNOBSERVABLE /
L2_UNOBSERVABLE) the free per-frame solve cannot separate the span from the
roll: a shorter wing rolled further projects like the true wing. Under noise
the solver then returns, e.g., L2 = 4-6 m (true 20 m) with a 25-80 deg roll
error, and the frame can still be ACCEPTED, because its reprojection is good.
The trajectory filter takes that rotation as a measurement (inflated noise,
but no outlier gate), and the constant-acceleration model carries the error
for ~10 frames. The filtered keypoints are then drawn with the scenario's
constant geometry, so the wrong roll on the full 20 m wing reprojects 40-60 px
off, while the solver's short wing had hidden it. These are not flips (the
observed fin agrees with the solution), so FixFlip does not touch them.

The fix. The aircraft is rigid, so its size is estimated from the frames
that measure it and held fixed where it cannot be measured. The estimate is
CAUSAL (``causal_geometry``): frame i's L1 / L2 / alpha are each the median of
the solver's own per-frame values over the solver-accepted frames among the
last ``history_frames`` frames up to and including i (0 = every frame so
far), counting only the values the solver reports usable, once the window
holds at least ``min_usable`` of them. Otherwise (e.g. a knife-edge stretch
longer than the window) its last such estimate is held; before there is
one, the median of all the window's values, usable or not, is used -- so a
lone usable outlier never overrides a median of many. Every frame with a
solution -- accepted and hard-rejected -- gets a POSE-ONLY fit
(``flip_fix.pose_fit``: rotation + reference-point bearing, |t| = range, the
same weighted reprojection + velocity-alignment residuals as
``joint_solver``) with its geometry held fixed, seeded from its current
solution. The fit becomes the frame's Computed
solution (3D, reprojected 2D, Results). With the span fixed, the roll is
observable again from the wing's image length and tilt -- up to the roll
mirror: when the frame has an observed fin, the rigid fit's mirror (and
head/tail turn) is fitted too and the frame's own fin picks the branch
(``refit_frame``). FixFlip's held-size fits cannot do that for a frame whose
own span collapsed (no distinct mirror with a 3 m wing); its free-span fin
fit (``flip_fix.fin_fit``) only turns the fin up, about 30 deg off; with the
rigid span the roll is right.

A hard-rejected frame is ACCEPTED when the rigid fit cures its rejection:
every hard reason is one a free-size solve can cause (``flip_fix.
FLIP_CURABLE``: BOUND_ACTIVE, L2_RANGE_NOT_MET, NONPHYSICAL, FIT_INCONSISTENT,
BODY_AXIS_FLIPPED) and the refit pose passes the solver's checks (nose along
V, the chi-square test, the geometry within the bounds; ``flip_fix.
unreject_check``). Its Rejection becomes an accept (``rigid_refit_cleared``
lists the cleared reasons; L1 / L2 / alpha unusable -- they are the
estimate's, not this frame's). Accepted frames keep their Rejection (and so their usable
flags) unchanged.

Without a fin the fit is local: it keeps a flipped (inverted / head-tail)
pose flipped. Run it after Fix Flip and before Filter All. It uses no future frame (and
Fix Flip, before it, looks at each frame alone). Re-running it is idempotent:
it first undoes any earlier refit (``doc["Rigid_refit"]["prev_P"]`` /
``["prev_rejection"]``). Fix Flip undoes it too (it decides from the solver's
own solutions), and a re-solve clears ``doc["Rigid_refit"]``.

Evidence (TEST4, 7121 frames, 3.375 px 2D / 3 deg velocity noise, joint
constrained, after Fix Flip; causal, all history -- the same as one scenario
median for every frame): the filtered rotation
error p99 / max went from 11.3 / 50.7 deg to 2.9 / 4.5 deg, with no frame
above 20 deg (23 before). The knife-edge frames 3078 / 4902 / 6721 (1-based)
went from 20 / 34 / 31 deg to under 1 deg (frames 4901 / 4904 -- span
collapsed to 3.4 m, the fin against the solve -- leave Fix Flip ~31 deg off
after its free-span fin fit and refit to 1.3 / 2.0 deg; with ``fin_fit`` off
they need the refit's fin branch choice: without it they refit inverted
and the filter max is 85 deg). All 94 rejected frames there
(BOUND_ACTIVE, some also L2_RANGE_NOT_MET) passed the check and were
accepted. Per history window: see docs/log_changes.md.
"""
import bisect

import numpy as np

import main as algo
import flip_fix as ff

REFIT_PARAMS = {
    "unreject": True,     # accept a rejected frame whose rejection the refit cures
    "history_frames": 0,  # causal size window: last N frames (0 = all so far)
    "min_usable": 10,     # usable values a window needs to set the size
}
GEOM_KEYS = ("L1", "L2", "alpha")

# pose_fit's residuals are 1e6 each when a point falls behind the camera.
_CHI2_FAILED = 1e10


def undo_refit(doc):
    """Restore frame ``doc``'s pre-refit Computed solution and Rejection and
    drop its ``Rigid_refit`` block. Returns True when there was one."""
    b = doc.get("Rigid_refit")
    if not b:
        if "Rigid_refit" in doc:
            doc["Rigid_refit"] = None
        return False
    if b.get("prev_P") is not None:
        algo.store_computed(doc, np.asarray(b["prev_P"], dtype=float))
    if b.get("unrejected"):
        doc["Rejection"] = b.get("prev_rejection")
    doc["Rigid_refit"] = None
    return True


def undo_scenario(docs):
    """``undo_refit`` on every frame; returns how many were refit."""
    return sum(undo_refit(d) for d in docs)


def refit_frame(doc, geom, unreject=True):
    """Re-fit one frame's pose with geometry ``geom`` held fixed.

    Seeded from the frame's current Computed rotation. When the frame has a
    usable observed fin (``flip_fix.fin_observation``), the rigid fit's roll
    mirror (and, nose against V, its head/tail turn) is fitted too and the
    fin picks the branch, exactly as in FixFlip (``flip_fix.branch_fits`` /
    ``fin_choice``, the frame's own fin only): with a span the frame could
    not measure (knife-edge, collapsed to a few metres), FixFlip's own-size
    fits have no distinct mirror (its free-span ``fin_fit`` only turns the
    fin), so the rigid size is the first chance to tell the branches apart. On success the fit becomes the Computed solution
    and ``doc["Rigid_refit"]`` = {"prev_P" (the keypoints before), "chi2",
    "rot_change_deg", "rejected", "unrejected", "geometry", "branch"
    ("refit": the local fit, or "mirror" / "head_tail": the fin chose that
    branch), "fin_cos" ({branch: cosine} or None)}, plus "unreject" (the
    check's numbers) for a rejected frame and "prev_rejection" when it was
    accepted. Returns the block, or None (the frame is left as it was) when
    it has no full solution or the fit fails.
    """
    P0 = ff._points(doc)
    R0 = None if P0 is None else ff.body_rotation(P0)
    if R0 is None:
        return None
    try:
        P, chi2 = ff.pose_fit(ff.solver_inputs(doc), geom, R0)
    except Exception:
        return None
    R = ff.body_rotation(P)
    if R is None or not np.isfinite(chi2) or chi2 >= _CHI2_FAILED:
        return None
    branch, cos = "refit", None
    o = ff.fin_observation(doc)
    if o is not None and np.linalg.norm(o) >= ff.FLIP_PARAMS["fin_min_px"]:
        try:
            br = ff.branch_fits(doc, geom, P=P)
        except (ValueError, np.linalg.LinAlgError):
            br = []
        br = [b for b in br if b[1] < _CHI2_FAILED]
        if br:
            c, cos = ff.fin_choice(doc, br)
            if cos is not None:
                cos = {("refit" if b[3] == "solved" else b[3]): float(x)
                       for b, x in zip(br, cos)}
            if c:                       # an alternative branch: switch to it
                P, chi2, R, branch = br[c]
    rej = doc.get("Rejection") or {}
    rejected = bool(rej.get("reject"))
    block = {"prev_P": P0.tolist(), "chi2": float(chi2),
             "rot_change_deg": float(ff.rotation_angle_deg(R0, R)),
             "rejected": rejected, "unrejected": False,
             "geometry": dict(geom), "branch": branch, "fin_cos": cos}
    algo.store_computed(doc, P)
    if rejected:
        ok, chk = ff.unreject_check(doc, P, chi2, geom, rej=rej)
        block["unreject"] = chk
        if unreject and ok:
            block["unrejected"] = True
            block["prev_rejection"] = doc.get("Rejection")
            doc["Rejection"] = ff._accepted(rej, chk, "rigid_refit_cleared")
    doc["Rigid_refit"] = block
    return block


def _median_sorted(s):
    """np.median of an already sorted list."""
    m = len(s)
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def causal_geometry(docs, history_frames=0, min_usable=10):
    """Per-frame CAUSAL rigid geometry: a list, one {"L1", "L2", "alpha"} (or
    None) per frame.

    Frame i's value of each size is the median of the solver's own per-frame
    values (``flip_fix.solved_points``: before any Fix Flip switch) over the
    solver-accepted frames (``flip_fix.chain_indices``) among frames
    ``[i - history_frames + 1, i]`` (``history_frames`` 0: ``[0, i]``),
    counting only those the solver flags usable (``Rejection.usable``) --
    provided the window holds at least ``min_usable`` of them (capped at
    ``history_frames``). Otherwise the last such estimate is held; before
    there is one, the median of all the window's values, usable or not, is
    used, else the last of those. So a lone (possibly outlying) usable value never overrides a
    median of many. None until every size has a value.
    """
    n = len(docs)
    N = int(history_frames or 0)
    if N < 0:
        raise ValueError("history_frames must be >= 0")
    k_min = max(1, int(min_usable))
    if N:
        k_min = min(k_min, N)
    good = [None] * n           # per frame: {key: value} usable values
    every = [None] * n          # per frame: {key: value} all values
    for i in ff.chain_indices(docs):
        d = docs[i]
        vals = dict(zip(GEOM_KEYS, ff._shape(ff.solved_points(d))))
        usable = (ff.solved_rejection(d) or {}).get("usable") or {}
        every[i] = vals
        good[i] = {k: v for k, v in vals.items() if usable.get(k, True)}
    win = {k: ([], []) for k in GEOM_KEYS}      # sorted (usable, all) values
    held = {k: [None, None] for k in GEOM_KEYS}  # last (usable, all) medians

    def _add(i, sign):
        for j, src in enumerate((good, every)):
            for k, v in (src[i] or {}).items():
                lst = win[k][j]
                if sign > 0:
                    bisect.insort(lst, v)
                else:
                    del lst[bisect.bisect_left(lst, v)]

    out = []
    for i in range(n):
        _add(i, +1)
        if N > 0 and i - N >= 0:
            _add(i - N, -1)
        g = {}
        for k in GEOM_KEYS:
            if len(win[k][0]) >= k_min:
                held[k][0] = _median_sorted(win[k][0])
            if win[k][1]:
                held[k][1] = _median_sorted(win[k][1])
            g[k] = held[k][0] if held[k][0] is not None else held[k][1]
        out.append(None if any(v is None for v in g.values())
                   else {k: float(v) for k, v in g.items()})
    return out


def refit_scenario(docs, params=None, geometry=None, progress=None):
    """Run Rigid Refit over a solved scenario (``docs`` mutated in place).

    ``params`` overrides ``REFIT_PARAMS`` ("unreject", "history_frames",
    "min_usable"); each frame is refit with its causal geometry
    (``causal_geometry`` over the last "history_frames" frames), or with ``geometry`` {"L1", "L2",
    "alpha"} for every frame when given. ``progress(k, n)`` is an optional
    callback per frame. Any earlier refit is undone first. See
    ``refit_frame`` for what each frame gets; a frame with no geometry yet
    (no accepted frame up to it) is left as it is.

    Returns {"n_refit", "n_rejected" (refit frames that were rejected),
    "n_unrejected", "unrejected_idx", "n_fin_switched", "fin_switched_idx"
    (frames the fin turned to the rigid fit's mirror / head-tail branch),
    "n_failed", "failed_idx",
    "n_no_geometry", "no_geometry_idx", "rot_change_deg" ({"p50", "p99",
    "max"} over the refit frames, or None), "n_changed_10deg" (frames whose
    rotation moved more than 10 deg), "geometry" (the last frame's, or
    ``geometry``; None if none), "params"}.
    """
    p = dict(REFIT_PARAMS)
    p.update(params or {})
    p["history_frames"] = int(p["history_frames"] or 0)
    undo_scenario(docs)
    frames = [i for i, d in enumerate(docs)
              if (P := ff._points(d)) is not None
              and ff.body_rotation(P) is not None]
    if geometry is not None:
        geoms = [dict(geometry)] * len(docs)
    else:
        geoms = causal_geometry(docs, p["history_frames"], p["min_usable"])
    last = next((g for g in reversed(geoms) if g is not None), None)
    summary = {"n_refit": 0, "n_rejected": 0, "n_unrejected": 0,
               "unrejected_idx": [], "n_fin_switched": 0,
               "fin_switched_idx": [], "n_failed": 0, "failed_idx": [],
               "n_no_geometry": 0, "no_geometry_idx": [],
               "rot_change_deg": None, "n_changed_10deg": 0,
               "geometry": None if last is None else dict(last), "params": p}
    changes = []
    for k, i in enumerate(frames):
        if geoms[i] is None:
            summary["no_geometry_idx"].append(i)
            b = None
        else:
            b = refit_frame(docs[i], geoms[i], p["unreject"])
            if b is None:
                summary["failed_idx"].append(i)
        if b is not None:
            changes.append(b["rot_change_deg"])
            summary["n_rejected"] += b["rejected"]
            if b["unrejected"]:
                summary["unrejected_idx"].append(i)
            if b["branch"] != "refit":
                summary["fin_switched_idx"].append(i)
        if progress is not None:
            progress(k + 1, len(frames))
    summary["n_refit"] = len(changes)
    summary["n_failed"] = len(summary["failed_idx"])
    summary["n_no_geometry"] = len(summary["no_geometry_idx"])
    summary["n_unrejected"] = len(summary["unrejected_idx"])
    summary["n_fin_switched"] = len(summary["fin_switched_idx"])
    if changes:
        c = np.asarray(changes)
        summary["rot_change_deg"] = {
            "p50": float(np.percentile(c, 50)),
            "p99": float(np.percentile(c, 99)),
            "max": float(c.max())}
        summary["n_changed_10deg"] = int(np.sum(c > 10.0))
    return summary
