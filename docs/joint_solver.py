"""
Joint single-shot reconstruction of an aircraft from one image.

Estimates, in one bounded weighted least-squares problem:
    L1     body length            [m]
    L2     wingspan               [m]
    alpha  wing attachment point  [0 = tail, 0.5 = middle, 1 = nose]
    R, t   6-DOF pose, camera frame (|t| = D is imposed exactly)

Inputs: 4 keypoints in pixels (tail, nose, left tip, right tip) with optional
confidence scores, the range D, and the velocity V (its direction is the body axis).

The range sets only the scale: L1, L2 and |t| are all proportional to D, while R
and alpha are independent of it. A relative error x% in D gives exactly x% in the
sizes and nothing else, so D is imposed as a hard constraint and kept out of the
noise model.

Parametrisation -- this is what makes every constraint a plain box bound:
    g   = log(L1 / D)        ->  L1 = D*exp(g)        (positivity is automatic)
    rho = log(L1 / L2)       ->  L2 = D*exp(g - rho)
    (1/k)*L2 <= L1 <= k*L2   <=> |rho| <= log k
    L1min <= L1 <= L1max     <=> log(L1min/D) <= g <= log(L1max/D)
    wings attach near the body segment (default allows a little beyond either end,
    e.g. backward-swept wings crossing behind the tail)        <=>  alpha_min <= alpha <= alpha_max

Unknowns (8):   rvec(3), um, vm, g, rho, alpha
Residuals (10): 4 weighted reprojection errors (8) + body axis vs velocity (2 of 3)
so the problem carries 2 degrees of redundancy when all four points are usable.

IMPORTANT -- how to read the output. These bounds limit how wrong an answer can be;
they do not recover information the image does not contain. An active bound is a
reject signal, not a measurement: when `at_bound` is True the reported value sits
where the constraint put it, and the error has partly moved into the OTHER unknowns.
Set every bound at the physical limit, never at the expected value. Use the
`*_reliable` flags and `dof` rather than the estimates alone.

REJECTION. The primary output is `reject` plus `reasons` and `usable`. Reason codes:

  HARD -- the solution is wrong or meaningless, do not use any of it:
    SOLVER_FAILED      no convergence, or a non-finite result
    BODY_AXIS_FLIPPED  the fitted nose points away from V. Almost always swapped
                       tail/nose labels. Needs its own check because the cross-product
                       velocity residual is zero for BOTH alignments. 100% precision.
    UNDERDETERMINED    dof < 0: fewer usable keypoints than unknowns
    BOUND_ACTIVE       a size / ratio constraint is holding the solution; the value is a
                       limit, not a measurement, and the error has partly moved into the
                       other unknowns
    FIT_INCONSISTENT   cost fails a chi-square test at p_value: a bad keypoint, swapped
                       labels, or a velocity that is not along the body (e.g. crabbing)
    NONPHYSICAL        L1, L2 or alpha outside the plausible range
    L2_RANGE_NOT_MET   the approximate L2 bound was requested but not achieved
    ILL_CONDITIONED    cond(J) > cond_max

  SOFT -- the fit is sound but this view does not observe everything:
    L1_UNOBSERVABLE    short projected body or near nose-on
    L2_UNOBSERVABLE    short projected wing or near broadside
    ROLL_UNOBSERVABLE  near broadside: span and roll trade off against each other
    ALPHA_UNOBSERVABLE sigma_alpha above gate_sigma_alpha
    ALPHA_AT_BOUND     alpha sits at alpha_min/max (common for a wing crossing near the
                       tail, alpha ~ 0.1, under noise). Only alpha and L1 -- which hinges
                       on where the wings cross the body -- are affected: on TEST4 at
                       3 px the rotation and the range-reference point of these frames
                       were as accurate as accepted frames, L1 was ~17% off. So they are
                       flagged not usable instead of rejecting the frame.
    NO_REDUNDANCY      dof == 0: solvable, but the cost is identically zero so the
                       consistency check cannot run
    OUTLIER_SUSPECTED  (outlier_mode='flag') a gross outlier was detected (a keypoint
                       residual over outlier_sigma, or FIT_INCONSISTENT) and `outlier_idx`
                       holds the best-guess bad keypoint. The frame's reject state is left
                       as the fit found it -- the guess is not reliable enough to act on
                       from one frame (see OUTLIER_MODES); it is meant for a cross-frame
                       consumer to repair, or just to surface the suspect in the UI.
    OUTLIER_ROBUST     (outlier_mode='robust') an inconsistent frame was re-solved with a
                       robust (soft_l1) loss that down-weighted the outlier, and the result
                       is now consistent. The point is softened, not dropped.
    KEYPOINT_OUTLIER   (outlier_mode='drop') a single gross-outlier keypoint was dropped
                       (weight set to 0) and the pose refit on the other three points + the
                       velocity. The dropped index is in `outlier_idx`; the refit carries
                       NO_REDUNDANCY (dof 0), so its outputs rest on three points, not four.
                       Only ever fires for ONE point -- a frame needing two drops stays
                       rejected. EXPERIMENTAL: identification is unreliable from one frame

WHAT NO CHECK CAN CATCH. If the detector swaps the LEFT and RIGHT wingtip labels, the
result is an exact 180 deg roll error with a perfectly normal cost. This is a true
ambiguity, not a detection failure: the model is a planar cross, a 180 deg roll about
the body axis maps it onto itself with the tips exchanged, so the two configurations
produce the identical image. Everything else survives it -- in 300 trials L1 was off by
0.14 m, L2 by 0.04 m, alpha by 0.0007 and the centre by 0.009 m, and the 3D point set
matched to 0.13 m once the tips were relabelled. Only the left/right identity and the
roll angle are wrong. Resolve it in the detector or across frames; it cannot be resolved
here, and `reject` will not fire on it.

Returned dict:
    reject, reasons, hard_reasons, soft_reasons, usable   the verdict, see above
    axis_dot, cost_threshold    the numbers behind BODY_AXIS_FLIPPED and FIT_INCONSISTENT
    L1, L2, alpha, R, t, rvec   the estimate
    P                           (4,3) the 3D keypoints, same order as the input
    reproj_resid                (4,) per-keypoint reprojection residual in units of sigma,
                                unweighted; the outlier stage keys on its largest entry
    outlier_idx                 index of the keypoint dropped as an outlier, or None
    sigma_L1, sigma_L2          1-sigma from (J^T J)^-1; meaningless if at_bound
    sigma_alpha                 closed form sqrt(2)*sigma_px/body_px, weight-corrected
    cost                        final weighted cost; compare against dof
    dof                         expected value of cost if the model is right
    at_bound                    any bound active (size/ratio -> reject the frame,
                                alpha -> ALPHA_AT_BOUND, see above)
    size_at_bound,              which one, so you know which outputs are suspect
      ratio_at_bound,
      alpha_at_bound
    L1_reliable,                per-parameter verdicts, see the gate table below
      L2_reliable,
      alpha_reliable
    view_angle_deg              angle between V and the bearing to the target
    body_px, wing_px            projected segment lengths
    weights, n_eff_points       weights actually used
    jac_cond, rank_ok           conditioning; rank_ok False -> do not use the frame
    L2_in_range                 False if L2_range was requested but not met (see below)
    success                     solver convergence flag

Gates, measured over 2500 frames spanning view angles 0-90 deg at 0.5 px noise
(12.4% of frames had |L1 err| > 1 m, 4.3% had |L2 err| > 1 m):
    body_px < 120            catches 72% of bad L1   (fires on 13% of frames)
    view angle < 8 deg       catches 52% of bad L1
    view angle > 80 deg      catches 89% of bad L2
    any size/ratio bound     0% false alarms -- always reject
These are geometric thresholds calibrated at 0.5 px; they are not rescaled with
sigma_px (the L1 error also depends on the velocity noise and the view angle, so it
does not follow body_px/sigma_px alone). A consumer that fuses frames (e.g. the
trajectory filter) can down-weight rather than drop the outputs they flag.
Nose-on and broadside fail for different reasons: nose-on foreshortens the body so
L1 is not measurable, while broadside keeps the projection healthy but makes wingspan
trade off against roll. A projected-length gate alone will not catch broadside.

Requires numpy and scipy.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import chi2 as _chi2

__all__ = ["solve_joint", "sequential_init"]

_W_COUNT = 0.1      # a point with weight below this is not counted in dof
_BOUND_TOL = 1e-4   # distance from a bound at which it counts as active


RANGE_REFERENCES = ("body_center", "wing_center")

# How a single gross-outlier keypoint is handled. Detection triggers when the
# largest per-keypoint reprojection residual exceeds outlier_sigma OR the frame
# trips FIT_INCONSISTENT -- keying on the per-point residual too matters, because a
# robust loss (huber/soft_l1) or a very strict p_value can keep the global chi-square
# from ever firing even with a gross outlier present (and under a robust loss the
# outlier's residual stays large, so the residual trigger catches it).
# A >5 sigma keypoint can be DETECTED from one frame but not reliably LOCALISED: the
# cross model has only 2 DOF of redundancy, so dropping any one point leaves an exactly
# determined system (every "which point is bad" hypothesis refits with cost ~0) and the
# left/right wingtips are near-symmetric. Over ~560 synthetic single-outlier frames the
# best single-frame identifier still mislabelled the culprit ~40% of the time it was
# confident, so 'drop' can emit a confidently wrong pose -- it is opt-in, not the default.
#   'off'    no outlier handling (legacy behaviour)
#   'flag'   detect + report a best-guess `outlier_idx` with an OUTLIER_SUSPECTED soft
#            reason, but KEEP the hard reject. The reliable repair is cross-frame, so the
#            multi-frame pipeline consumes this flag and fills the frame from neighbours.
#   'robust' on inconsistency, re-solve with a soft_l1 loss (down-weight, do NOT drop);
#            accept if it becomes consistent. No hard identification needed.
#   'drop'   single-frame salvage: drop the best-guess keypoint (weight set to an exact 0,
#            not the min_weight floor), refit on the other 3 + velocity, accept if no
#            longer hard-rejected. EXPERIMENTAL -- see the ~40% caveat above.
OUTLIER_MODES = ("off", "flag", "robust", "drop")


def _local_points(L1, L2, alpha, range_reference="body_center"):
    """Keypoints in the aircraft frame: x = right wing, y = nose, z = up.

    The origin is the point the range D is measured to: the body centre
    (``"body_center"``, the paper's convention) or the wing midpoint / body-wing
    crossing (``"wing_center"``, e.g. datasets whose range is to the wing centre).
    """
    yw = (alpha - 0.5) * L1
    P = np.array([[0.0, -L1/2, 0.0],           # 1 tail
                  [0.0, +L1/2, 0.0],           # 2 nose
                  [-L2/2, yw, 0.0],            # 3 left tip
                  [+L2/2, yw, 0.0]])           # 4 right tip
    if range_reference == "wing_center":
        P[:, 1] -= yw
    return P


def _unpack(th, D):
    R = Rot.from_rotvec(th[:3]).as_matrix()
    d = np.array([th[3], th[4], 1.0])
    t = D * d / np.linalg.norm(d)                        # |t| = D exactly (range reference point)
    return R, t, D*np.exp(th[5]), D*np.exp(th[5]-th[6]), th[7]


def _residuals(th, uv, Vhat, D, s_uv, s_V, w, range_reference="body_center"):
    R, t, L1, L2, alpha = _unpack(th, D)
    P = _local_points(L1, L2, alpha, range_reference) @ R.T + t
    if np.any(P[:, 2] <= 0):                             # behind the camera: push the solver back
        return np.full(11, 1e6)
    # weight w_i scales point i's residual, i.e. that point is treated as having noise s_uv / w_i
    reproj = ((P[:, :2]/P[:, 2:3] - uv) * (w[:, None]/s_uv)).ravel()   # 8
    align = np.cross(R[:, 1], Vhat) / s_V                              # 3 components, rank 2
    return np.concatenate([reproj, align])


def sequential_init(uv, Vhat, D):
    """Closed-form solution of the original sequential method; the starting point for the fit.

    Returns (R, L1, L2). Degenerate inputs fall back to safe values rather than raising.
    """
    r = lambda p: np.array([p[0], p[1], 1.0])
    um = 0.5*(uv[0] + uv[1])
    Pm = D * r(um) / np.linalg.norm(r(um))
    A = np.zeros((6, 3))
    A[:3, 0] = r(uv[0]); A[:3, 2] = Vhat                 # P1 = Pm - h*Vhat  (tail)
    A[3:, 1] = r(uv[1]); A[3:, 2] = -Vhat                # P2 = Pm + h*Vhat  (nose)
    l1, l2, _ = np.linalg.lstsq(A, np.r_[Pm, Pm], rcond=None)[0]
    P1, P2 = l1*r(uv[0]), l2*r(uv[1])
    d3, d4 = r(uv[2]), r(uv[3])
    denom = d4 @ Vhat                                    # -> 0 at broadside views
    a = (d3 @ Vhat) / denom if abs(denom) > 1e-12 else 1.0
    l3 = 2*D / np.sqrt(max(d3@d3 + a*a*(d4@d4) + 2*a*(d3@d4), 1e-12))
    P3, P4 = l3*d3, l3*a*d4
    y = P2 - P1; x = P4 - P3
    if np.linalg.norm(y) < 1e-9 or np.linalg.norm(x) < 1e-9:
        R = np.eye(3)
    else:
        y = y/np.linalg.norm(y); x = x/np.linalg.norm(x)
        U, _, Vt = np.linalg.svd(np.c_[x, y, np.cross(x, y)])
        R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt   # nearest rotation
    return R, float(np.linalg.norm(P2-P1)), float(np.linalg.norm(P4-P3))


# ---- conservative library defaults for solve_joint ------------------------
# These back the solve_joint signature below and are the fallback when a caller
# (e.g. a unit test) omits an argument. They are deliberately conservative --
# every safety gate on. The APP's defaults live in main.DEFAULT_ALGO_PARAMS and
# are passed explicitly on every solve, so the two are allowed to differ (the
# product config may loosen or disable gates). Solver-internal knobs with no GUI
# control (scores / score_power / score_mode / min_weight / range_reference) stay
# literal in the signature.
DEFAULT_SOLVER_PARAMS = {
    "sigma_px": 1.0,
    "sigma_V_deg": 1.0,
    "ratio_max": 6.0,
    "alpha_range": (-1.0, 1.0),
    "loss": "linear",
    "f_scale": 3.0,
    "outlier_mode": "flag",
    "outlier_sigma": 5.0,
    "p_value": 1e-5,
    "cond_max": 1e7,
    "plausible_L": (0.5, 200.0),
    "gate_px": 120.0,
    "gate_angle_deg": (8.0, 80.0),
    "gate_sigma_alpha": 0.05,
}
_DP = DEFAULT_SOLVER_PARAMS      # short alias for the signature defaults below


def solve_joint(kp_px, V, D, f, cx, cy,
                sigma_px=_DP["sigma_px"], sigma_V_deg=_DP["sigma_V_deg"],
                scores=None, score_power=1.0, score_mode='absolute', min_weight=1e-3,
                ratio_max=_DP["ratio_max"], L1_range=None, L2_range=None,
                alpha_range=_DP["alpha_range"],
                loss=_DP["loss"], f_scale=_DP["f_scale"],
                outlier_mode=_DP["outlier_mode"], outlier_sigma=_DP["outlier_sigma"],
                p_value=_DP["p_value"], cond_max=_DP["cond_max"],
                plausible_L=_DP["plausible_L"],
                gate_px=_DP["gate_px"], gate_angle_deg=_DP["gate_angle_deg"],
                gate_sigma_alpha=_DP["gate_sigma_alpha"],
                range_reference="body_center"):
    """
    Geometry
      kp_px       (4,2) pixel keypoints, order: tail, nose, left wingtip, right wingtip.
                  Left/right must be consistent; swapping them flips the roll axis.
      V           (3,) velocity in camera coordinates. Only its direction is used.
      D           range [m] to the point named by ``range_reference``.
      f, cx, cy   intrinsics in pixels.
      range_reference
                  'body_center' (default, the paper's convention: D is the range to
                  (P1+P2)/2) or 'wing_center' (D is the range to the wing midpoint,
                  i.e. the body-wing crossing). Using the wrong one shifts the whole
                  solution along the line of sight by up to |alpha - 0.5| * L1.

    Noise model
      sigma_px    localisation accuracy [px] of a keypoint whose score is 1.
      sigma_V_deg accuracy of the velocity DIRECTION [deg]. If the velocity is given in
                  m/s with per-component noise sigma_v, use degrees(sigma_v / |V|).
                  This dominates the L1 error: 2 deg costs more than 1 px of keypoints.

    Confidence scores
      scores      (4,) detector confidences in [0,1]; None means all 1 (identical to the
                  unweighted solve). Point i is treated as having noise sigma_px / w_i
                  with w_i = score_i**score_power, so a low score widens that point's
                  error bar instead of deleting it.
      score_power exponent p if the detector behaves like sigma ~ s**-p. Calibrate by
                  plotting actual pixel error against reported score on a validation set.
      score_mode  'absolute' takes the scores at face value -- correct only if they
                  really track 1/sigma. Note the consequence: if every score on a frame
                  is 0.5, the keypoints as a group lose weight against the velocity and
                  the fit drifts toward V.
                  'relative' rescales so the best point has weight 1, keeping only the
                  relative trust between points. Prefer it for uncalibrated scores.
      min_weight  floor on the weights so the Jacobian stays conditioned. A floored point
                  still pulls on the solution slightly -- see `dof` before trusting a
                  frame with two or more near-zero scores.

    Constraints -- set these at PHYSICAL limits only; see the module docstring.
      ratio_max   k in (1/k)*L2 <= L1 <= k*L2. None disables it.
      L1_range    (min, max) in metres. Exact. Use when the target class is known.
      L2_range    (min, max) in metres. APPROXIMATE: L1, L2 and their ratio cannot all
                  three be boxed at once in this parametrisation (bounding L2 means
                  bounding g - rho, a linear constraint, not a box). It is imposed as a
                  rho box evaluated at the starting g, so check `L2_in_range` in the
                  result; if it comes back False, prefer L1_range plus ratio_max.
      alpha_range default (-1,1) lets the wing crossing sit on the body segment [0,1] or
                  a little beyond either end (e.g. backward-swept wings crossing behind the
                  tail). Do NOT tighten it: an active alpha bound degraded L1 by 4x and the
                  wingtip positions by 6x on an aircraft that violated nothing physical.

    Robustness
      loss        scipy loss for outliers the detector did not flag ('soft_l1', 'huber').
                  Applies to ALL residuals including the velocity term, though with the
                  default f_scale the velocity term is barely affected. It supplements
                  correct scores rather than replacing them, and it invalidates the
                  (J^T J)^-1 covariance, so sigma_L1/sigma_L2 become indicative only.
      f_scale     soft threshold of that loss, in units of sigma.
      outlier_mode
                  how a single gross-outlier keypoint is handled once a frame trips
                  FIT_INCONSISTENT -- one of OUTLIER_MODES: 'off', 'flag' (default),
                  'robust', 'drop'. See the OUTLIER_MODES comment for the full semantics
                  and the reliability caveat: a >5 sigma keypoint can be detected but not
                  reliably localised from one frame, so 'drop' is experimental and 'flag'
                  (report + keep rejected, let a cross-frame consumer repair it) is the
                  safe default. All modes set `outlier_idx` on an inconsistent frame.
      outlier_sigma
                  (mode 'drop' only) how many sigma the suspect keypoint's reprojection
                  residual must exceed before it is dropped and the pose refit. Default 5.

    Gates
      gate_px, gate_angle_deg, gate_sigma_alpha  thresholds behind the observability
                  verdicts. Calibrated so each fires on about 1% of clean frames.
      p_value     significance of the chi-square consistency test on the final cost.
                  1e-3 is conservative; raise it to reject more aggressively.
      cond_max    condition number of the Jacobian above which the fit is called broken.
                  Note this is a safety net only: measured against the geometric gates it
                  caught nothing they missed, so do not rely on it as a primary criterion.
      plausible_L (min, max) metres for a sanity check on L1 and L2, used even when no
                  size bound was requested.

    Verdict (see the module docstring for the full reason list)
      reject      True if any HARD reason fired: the solution is wrong or meaningless.
      reasons     all reason codes, hard first.
      usable      per-output booleans: L1, L2, alpha, rotation, position.
    """
    # ---- validate ----
    kp = np.asarray(kp_px, float)
    if kp.shape != (4, 2):
        raise ValueError(f"kp_px must be (4,2) [tail, nose, left tip, right tip], got {kp.shape}")
    Vhat = np.asarray(V, float).ravel()
    if Vhat.shape != (3,) or not np.isfinite(Vhat).all() or np.linalg.norm(Vhat) == 0:
        raise ValueError("V must be a finite non-zero 3-vector")
    Vhat = Vhat/np.linalg.norm(Vhat)
    if not (np.isfinite(D) and D > 0):
        raise ValueError("D must be a positive range in metres")
    if not np.isfinite(kp).all():
        raise ValueError("kp_px contains non-finite values")
    if range_reference not in RANGE_REFERENCES:
        raise ValueError(f"range_reference must be one of {RANGE_REFERENCES}, got {range_reference!r}")
    if outlier_mode not in OUTLIER_MODES:
        raise ValueError(f"outlier_mode must be one of {OUTLIER_MODES}, got {outlier_mode!r}")

    uv = np.c_[(kp[:, 0]-cx)/f, (kp[:, 1]-cy)/f]
    s_uv, s_V = sigma_px/f, np.deg2rad(sigma_V_deg)

    # ---- weights ----
    if scores is None:
        w = np.ones(4)
    else:
        sc = np.asarray(scores, float).ravel()
        if sc.shape != (4,):
            raise ValueError(f"scores must have 4 entries, got {sc.shape}")
        w = np.clip(sc, 0.0, 1.0)**float(score_power)
        if score_mode not in ('absolute', 'relative'):
            raise ValueError("score_mode must be 'absolute' or 'relative'")
        if score_mode == 'relative' and w.max() > 0:
            w = w/w.max()
        w = np.maximum(w, min_weight)

    # ---- starting point: the closed-form sequential solution ----
    R0, L1_0, L2_0 = sequential_init(uv, Vhat, D)
    L1_0 = float(np.clip(L1_0, 1e-4*D, 0.5*D))
    L2_0 = float(np.clip(L2_0, 1e-4*D, 0.5*D))
    b = uv[1] - uv[0]
    a0 = float(np.clip((0.5*(uv[2]+uv[3]) - uv[0]) @ b / max(b @ b, 1e-18), 0.0, 1.0))
    # image of the range reference point: body midpoint, or the wing crossing on the body
    uv_ref = 0.5*(uv[0]+uv[1]) if range_reference == "body_center" else uv[0] + a0*b
    th0 = np.r_[Rot.from_matrix(R0).as_rotvec(), uv_ref,
                np.log(L1_0/D), np.log(L1_0/L2_0), a0]

    # ---- bounds ----
    lo = np.r_[[-np.inf]*7, alpha_range[0]]
    hi = np.r_[[+np.inf]*7, alpha_range[1]]
    if ratio_max is not None:
        lo[6], hi[6] = -np.log(ratio_max), np.log(ratio_max)
    if L1_range is not None:
        lo[5], hi[5] = np.log(L1_range[0]/D), np.log(L1_range[1]/D)
    if L2_range is not None:
        # approximate; see the docstring and the L2_in_range check below
        lo[6] = max(lo[6], th0[5] - np.log(L2_range[1]/D))
        hi[6] = min(hi[6], th0[5] - np.log(L2_range[0]/D))
    if np.any(lo > hi):
        raise ValueError("the requested bounds are mutually inconsistent")
    th0 = np.clip(th0, lo + 1e-9, hi - 1e-9)

    # ---- fit + verdict for a given weight vector --------------------------
    # Factored out so the outlier stage below can re-solve with one keypoint's
    # weight set to exactly 0 (fully removed, not merely floored at min_weight).
    def _fit_and_verdict(w, loss=loss, f_scale=f_scale, cond_max=cond_max):
        # ---- solve ----
        sol = least_squares(_residuals, th0, method='trf', bounds=(lo, hi), x_scale='jac',
                            loss=loss, f_scale=f_scale,
                            args=(uv, Vhat, D, s_uv, s_V, w, range_reference))
        R, t_ref, L1, L2, alpha = _unpack(sol.x, D)
        P = _local_points(L1, L2, alpha, range_reference) @ R.T + t_ref
        t = 0.5*(P[0] + P[1])                                # body centre (reported as before)
        # per-point reprojection residual in units of sigma, UNWEIGHTED so a gross
        # outlier shows regardless of its score; this is what KEYPOINT_OUTLIER keys on.
        reproj_resid = np.linalg.norm(P[:, :2]/P[:, 2:3] - uv, axis=1) / s_uv

        # ---- which bounds ended up active ----
        def _active(i):
            return bool((np.isfinite(lo[i]) and sol.x[i] - lo[i] < _BOUND_TOL) or
                        (np.isfinite(hi[i]) and hi[i] - sol.x[i] < _BOUND_TOL))
        size_at_bound, ratio_at_bound, alpha_at_bound = _active(5), _active(6), _active(7)
        at_bound = size_at_bound or ratio_at_bound or alpha_at_bound
        n_active = sum(_active(i) for i in range(8))

        # ---- degrees of freedom: cost should come out near this if the model is right ----
        dof = int(2*np.sum(w > _W_COUNT) + 2 - (8 - n_active))

        # ---- conditioning ----
        # Skip all-zero residual rows: a dropped (w=0) keypoint zeroes its two
        # reprojection rows, which would otherwise drive a spurious cond(J) -> inf.
        # With floored weights no row is zero, so this is a no-op for normal fits.
        Jnz = sol.jac[np.abs(sol.jac).sum(axis=1) > 0]
        sv = np.linalg.svd(Jnz, compute_uv=False) if Jnz.size else np.array([0.0])
        jac_cond = float(sv[0]/sv[-1]) if sv[-1] > 0 else np.inf

        # ---- uncertainty; only meaningful with no active bound and a linear loss ----
        try:
            C = np.linalg.inv(sol.jac.T @ sol.jac)
            sL1 = float(L1*np.sqrt(abs(C[5, 5])))
            sL2 = float(L2*np.sqrt(abs(C[5, 5] + C[6, 6] - 2*C[5, 6])))
        except np.linalg.LinAlgError:
            sL1 = sL2 = np.inf

        # ---- gates ----
        body_px = float(f*np.linalg.norm(uv[1]-uv[0]))
        wing_px = float(f*np.linalg.norm(uv[3]-uv[2]))
        view = float(np.degrees(np.arccos(np.clip(abs(Vhat @ (t/np.linalg.norm(t))), 0, 1))))
        # alpha is a ratio along the PROJECTED body, so its accuracy is set by the body's 2D
        # length in units of keypoint noise. Matches Monte-Carlo rms to ~25% for
        # body_px/sigma_px from 4 to 870. The weight term widens it for down-weighted ends;
        # a dropped (w=0) tail or nose makes alpha unobservable, hence the guard.
        w_body = (float(np.sqrt(0.5*(w[0]**-2 + w[1]**-2)))
                  if w[0] > 0 and w[1] > 0 else np.inf)
        sigma_alpha = float(np.sqrt(2.0)*sigma_px*w_body/body_px) if body_px > 0 else np.inf

        L2_in_range = True if L2_range is None else bool(L2_range[0] - 1e-6 <= L2 <= L2_range[1] + 1e-6)

        # ================= verdict =================
        # HARD reasons mean the solution is wrong or meaningless -> do not use it at all.
        # SOFT reasons mean the fit is sound but some outputs are not observable in this view.
        hard, soft = [], []

        if not (sol.success and np.isfinite(sol.x).all() and np.isfinite([L1, L2, alpha]).all()):
            hard.append('SOLVER_FAILED')
        # tail/nose labels swapped, or the solver settled on the anti-aligned branch: the
        # cross-product velocity residual is zero for BOTH alignments, so this must be checked
        # explicitly. 100% precision over the mixed population.
        axis_dot = float(R[:, 1] @ Vhat)
        if axis_dot <= 0:
            hard.append('BODY_AXIS_FLIPPED')
        if dof < 0:
            hard.append('UNDERDETERMINED')
        if size_at_bound or ratio_at_bound:
            hard.append('BOUND_ACTIVE')          # report the value as a limit, never as a measurement
        if not L2_in_range:
            hard.append('L2_RANGE_NOT_MET')
        if not (plausible_L[0] <= L1 <= plausible_L[1] and plausible_L[0] <= L2 <= plausible_L[1]
                and alpha_range[0] - 0.01 <= alpha <= alpha_range[1] + 0.01):
            hard.append('NONPHYSICAL')
        # fit consistency: cost follows chi^2(dof) when the model and the noise levels are right
        if dof > 0:
            cost_threshold = float(_chi2.ppf(1.0 - p_value, dof))
            if 2*sol.cost > cost_threshold:
                hard.append('FIT_INCONSISTENT')  # bad keypoint, swapped labels, or V not along the body
        else:
            cost_threshold = np.inf
            soft.append('NO_REDUNDANCY')         # dof == 0: cost is identically 0, nothing to check
        if jac_cond > cond_max:
            hard.append('ILL_CONDITIONED')

        # observability: which outputs this geometry actually supports
        if body_px < gate_px or view < gate_angle_deg[0]:
            soft.append('L1_UNOBSERVABLE')
        if wing_px < gate_px or view > gate_angle_deg[1]:
            soft.append('L2_UNOBSERVABLE')
            soft.append('ROLL_UNOBSERVABLE')     # at broadside span and roll trade off against each other
        if sigma_alpha >= gate_sigma_alpha:
            soft.append('ALPHA_UNOBSERVABLE')
        if alpha_at_bound:
            soft.append('ALPHA_AT_BOUND')        # alpha (and so L1) is a limit, not a measurement

        reject = bool(hard)
        usable = dict(
            L1=not (reject or alpha_at_bound) and 'L1_UNOBSERVABLE' not in soft,
            L2=not reject and 'L2_UNOBSERVABLE' not in soft,
            alpha=not (reject or alpha_at_bound) and 'ALPHA_UNOBSERVABLE' not in soft,
            rotation=not reject and 'ROLL_UNOBSERVABLE' not in soft,
            position=not reject,
        )

        return dict(
            reject=reject, reasons=hard + soft, hard_reasons=hard, soft_reasons=soft,
            usable=usable, axis_dot=axis_dot, cost_threshold=cost_threshold,
            L1=L1, L2=L2, alpha=alpha, R=R, t=t, t_ref=t_ref, range_reference=range_reference,
            rvec=Rot.from_matrix(R).as_rotvec(),
            P=P, reproj_resid=reproj_resid, outlier_idx=None,
            sigma_L1=sL1, sigma_L2=sL2, sigma_alpha=sigma_alpha,
            cost=float(2*sol.cost), dof=dof, success=bool(sol.success),
            weights=w.copy(), n_eff_points=float(np.sum(w)),
            jac_cond=jac_cond, rank_ok=bool(jac_cond < 1e8 and dof >= 0),
            at_bound=at_bound, size_at_bound=size_at_bound,
            ratio_at_bound=ratio_at_bound, alpha_at_bound=alpha_at_bound,
            L2_in_range=L2_in_range,
            view_angle_deg=view, body_px=body_px, wing_px=wing_px,
            L1_reliable=bool(not (at_bound or body_px < gate_px or view < gate_angle_deg[0])),
            L2_reliable=bool(not (at_bound or wing_px < gate_px or view > gate_angle_deg[1])),
            alpha_reliable=bool(sigma_alpha < gate_sigma_alpha and not alpha_at_bound),
        )

    # ---- outlier stage (see OUTLIER_MODES) ----------------------------------
    # A single keypoint off by many sigma (occlusion, a mislabelled or second-
    # aircraft point) is flagged when EITHER its own reprojection residual exceeds
    # outlier_sigma OR the frame trips FIT_INCONSISTENT. Keying on the per-point
    # residual matters: a robust loss (huber/soft_l1) or a very strict p_value can
    # keep the global chi-square from ever firing even with a 50 px outlier present
    # -- and under a robust loss the outlier's residual stays large (the fit does
    # not chase it), so the per-point trigger catches exactly those cases. What
    # happens next is set by `outlier_mode`. Note: on a degenerate view an outlier
    # along an unobservable direction (short body -> L1, broadside -> L2/roll) is
    # absorbed with a small residual and cannot be seen from one frame.
    # A weight of exactly 0 is a deliberate drop (an external temporal-outlier drop,
    # or the 'drop' branch below): the 3-point fit is rank-reduced, so relax the hard
    # conditioning net for it -- its weak directions are already reported by dof /
    # NO_REDUNDANCY and the soft observability gates, as in the internal drop.
    res = _fit_and_verdict(w, cond_max=(np.inf if np.any(w <= 0.0) else cond_max))
    k = int(np.argmax(res['reproj_resid']))     # best-guess culprit (see OUTLIER_MODES)
    triggered = (res['reproj_resid'][k] > outlier_sigma
                 or 'FIT_INCONSISTENT' in res['hard_reasons'])
    if outlier_mode != 'off' and triggered:
        res['outlier_idx'] = k

        if outlier_mode == 'flag':
            # detection only: keep the hard reject, surface the suspect so a
            # cross-frame consumer (the multi-frame pipeline) can act on it.
            res['soft_reasons'].append('OUTLIER_SUSPECTED')
            res['reasons'].append('OUTLIER_SUSPECTED')

        elif outlier_mode == 'robust':
            # soften (do NOT drop) with a robust loss and re-solve; accept if that
            # removes the inconsistency. No hard identification is needed.
            res2 = _fit_and_verdict(w, loss='soft_l1', f_scale=f_scale)
            res2['outlier_idx'] = k
            if not res2['reject']:
                res2['soft_reasons'].append('OUTLIER_ROBUST')
                res2['reasons'].append('OUTLIER_ROBUST')
                return res2

        elif outlier_mode == 'drop':
            # single-frame salvage: drop the suspect (weight set to an exact 0, not
            # the min_weight floor), refit on the other 3 + velocity. The refit has
            # dof 0 (6 reproj + 2 velocity - 8 unknowns) so NO_REDUNDANCY appears and
            # the chi-square check goes silent -- the drop is itself the consistency
            # evidence, and the 3 survivors still pin R, t and the observable sizes.
            # Only ONE point is ever dropped; two lost points give dof < 0
            # (UNDERDETERMINED), so a frame needing two drops rightly stays rejected.
            # EXPERIMENTAL: identification is unreliable, so this can salvage a frame
            # to a wrong pose -- compare against 'flag' before trusting it.
            if res['reproj_resid'][k] > outlier_sigma:
                w2 = w.copy()
                w2[k] = 0.0                      # exact zero: point fully excluded
                # the 3-point fit is exactly determined (dof 0), so one parameter is
                # inevitably weakly observed and cond(J) is large -- that is reported
                # by NO_REDUNDANCY and the soft observability gates, not by the hard
                # conditioning net, so relax cond_max for the refit.
                res2 = _fit_and_verdict(w2, cond_max=np.inf)
                if not res2['reject']:           # salvage succeeded
                    res2['outlier_idx'] = k
                    res2['soft_reasons'].append('KEYPOINT_OUTLIER')
                    res2['reasons'].append('KEYPOINT_OUTLIER')
                    return res2
    return res
