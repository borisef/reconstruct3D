"""Temporal trajectory filtering for multi-frame aircraft scenarios.

The per-frame solver (``main.solve_document``) reconstructs the aircraft 6-DOF
pose (x, y, z, yaw, pitch, roll) independently for every frame, so the resulting
trajectory is jittery and some frames are rejected (``doc["Rejection"]["reject"]``
leaves a ``null`` Computed solution -- a gap). This module treats the scenario as
a single rigid body in smooth motion and post-processes that sequence:

    1. Extract each accepted frame's pose (+ aircraft geometry) in the solver's
       camera frame. The motion model is applied directly in that frame. This
       is exact for a static camera; for a gimbal that rotates to track the
       target (e.g. TEST4) the camera frame is not inertial, so the
       constant-acceleration model only holds while the gimbal motion is smooth
       (the relative pose then still varies smoothly).
       A ``joint constrained`` frame that is accepted but flags an output as not
       usable (``Rejection.usable``: position / rotation / L1 / L2 / alpha) is
       handled by ``unusable_policy``: ``downweight`` (default) keeps it with
       its measurement std scaled by ``unusable_noise_scale`` (Kalman / poly
       weights) and lets the robust geometry estimates use such frames only
       until the first usable one arrives; ``exclude`` drops the flagged
       channels for that frame (the paper's strict per-frame reading -- a
       small or near-broadside target can then leave the position / rotation
       without any estimate for a long warm-up; the geometry, as under
       ``downweight``, uses all frames until the first usable one);
       ``ignore`` treats every accepted frame as fully usable.
    2. Filter the pose over the frame sequence, predicting through the rejected
       frames to fill the gaps. The time axis is each frame's ``Time_stamp``
       (seconds), ``dt_seconds`` after the previous frame where it has none
       (``frame_times``). EVERYTHING is CAUSAL (frame i uses only frames
       <= i), as a live tracker would be: the time axis, the tracked point
       (the first frame's ``Range_reference``) and every estimator, which
       produce nothing before the first measurement. Two choices:
         * ``kalman`` -- a constant-acceleration forward Kalman filter
           (predict-only on gap frames; no backward smoothing).
         * ``poly``   -- a trailing-window degree-N polynomial fit (the paper's
           "power-2 polynom with N-frame window"), extrapolated to each frame.
       The position of the point the range measures (``Range_reference``: the
       body centre, or the wings' crossing -- nose-on, the body centre's
       along-LOS position hinges on the unobservable L1 / alpha) is filtered as
       one 3-vector, with isotropic noise or noise split along / across the
       line of sight (``position_noise_model``), and the orientation on the
       rotation group SO(3) (``orientation_model``),
       so there is no Euler-angle wrap or gimbal lock. Selecting only some of the
       x/y/z or yaw/pitch/roll channels falls back to independent per-channel
       filters for those channels (unselected channels hold the last value).
       The rigid-body dimensions (body length, wing span, cross/alpha) are handled
       by ``geometry_mode``: a single robust value (``constant``, default), the
       same temporal filter (``filter``), or the raw per-frame estimate
       (``per_frame``).
    3. Rebuild the four keypoints from the filtered pose + geometry and reproject
       them to pixels through the pinhole model.

Nothing here mutates the raw ``Computed`` solution; results are written to a new
``doc["Filtered"]`` block (and returned), so the raw solve stays comparable.

The parameter handling mirrors ``main.algo_params`` / ``main.weight_params`` so
the GUI can treat filter params the same way (defaults < override, validated,
numbers coerced, bad values raise ``ValueError``).
"""

import numpy as np
from scipy.spatial.transform import Rotation

import aircraft_io as aio
import main as algo
import reconstruction_utils as ru


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
METHOD_OPTIONS = ["kalman", "poly"]
# How the rigid-body dimensions (body length, wing span, cross/alpha) are treated
# over the track: a single robust value (rigid), the same temporal filter as the
# pose, or the raw per-frame estimate (gaps forward-filled). All three are causal.
GEOMETRY_MODES = ["constant", "filter", "per_frame"]
# Orientation: filtered on the rotation group (default) or as three independent
# Euler angles (legacy; suffers angle wrap and gimbal lock near pitch +-90 deg).
ORIENTATION_MODELS = ["so3", "euler"]
# Position measurement noise: "los" -- meas_noise_pos_m along the line of sight
# (range error) and meas_noise_lateral_px (as metres at the frame's range)
# across it; "isotropic" -- meas_noise_pos_m on every axis.
POSITION_NOISE_MODELS = ["los", "isotropic"]
CHANNEL_NAMES = ["x", "y", "z", "yaw", "pitch", "roll"]
GEOM_CHANNELS = ["body_len", "wing_span", "cross"]
_POS_CHANNELS = {"x", "y", "z"}
_ANG_CHANNELS = {"yaw", "pitch", "roll"}
# Rejection.usable flag gating each geometry channel.
_GEOM_USABLE = {"body_len": "L1", "wing_span": "L2", "cross": "alpha"}
# What a frame flagged not-usable for a channel contributes to that channel.
UNUSABLE_POLICIES = ["downweight", "exclude", "ignore"]

DEFAULT_FILTER_PARAMS = {
    "method": "kalman",             # see METHOD_OPTIONS
    "dt_seconds": 1.0,              # frame step when frames carry no Time_stamp
    "use_timestamps": True,         # use each frame's Time_stamp (else dt_seconds)
    "channels": "x,y,z,yaw,pitch,roll",   # which channels the model filters
    "orientation_model": "so3",     # see ORIENTATION_MODELS
    "position_noise_model": "isotropic",  # see POSITION_NOISE_MODELS
    # Kalman (constant-acceleration / white-noise-jerk model):
    "process_noise_pos": 1.0,       # jerk PSD for x/y/z  (m^2/s^5 scale)
    "process_noise_ang": 1.0,       # jerk PSD for angles (rad^2/s^5 scale)
    "meas_noise_pos_m": 2.0,        # per-frame position std (m); along LOS for "los"
    "meas_noise_lateral_px": 2.0,   # per-frame cross-LOS position std (px), "los"
    "meas_noise_ang_deg": 5.0,      # per-frame angle std (deg)
    "init_cov": 100.0,              # initial variance of the rate/accel states
    # Frames whose solver verdict flags a channel as not usable:
    "unusable_policy": "downweight",  # see UNUSABLE_POLICIES
    "unusable_noise_scale": 3.0,    # std multiplier for "downweight" (>= 1)
    # Polynomial sliding window:
    "window_size": 5,               # N frames in the sliding window
    "poly_degree": 2,               # polynomial degree (2 = const acceleration)
    # Geometry (BodyLength/WingsSpan/Alpha): rigid aircraft -> constant by default.
    "geometry_mode": "constant",    # see GEOMETRY_MODES
    "process_noise_geom": 0.01,     # jerk PSD for geometry (filter mode, kalman)
    "meas_noise_geom": 1.0,         # per-frame geometry std (filter mode, kalman)
    # Behaviour:
    "fill_rejected": True,          # predict a pose for rejected/missing frames
    "angle_unwrap": True,           # unwrap yaw/pitch/roll ("euler" model only)
    "reproject_update_results": True,   # reproject filtered 3D to pixels
    # Rigid Refit step (rigid_refit.py, run before filtering), not the filter:
    "refit_history_frames": 0,      # causal size window, last N frames (0 = all)
}

_FLOAT_PARAMS = ("dt_seconds", "process_noise_pos", "process_noise_ang",
                 "meas_noise_pos_m", "meas_noise_lateral_px",
                 "meas_noise_ang_deg", "init_cov", "unusable_noise_scale",
                 "process_noise_geom", "meas_noise_geom")
_INT_PARAMS = ("window_size", "poly_degree", "refit_history_frames")
_BOOL_PARAMS = ("use_timestamps", "fill_rejected", "angle_unwrap",
                "reproject_update_results")
_CHOICE_PARAMS = (("method", METHOD_OPTIONS),
                  ("geometry_mode", GEOMETRY_MODES),
                  ("orientation_model", ORIENTATION_MODELS),
                  ("position_noise_model", POSITION_NOISE_MODELS),
                  ("unusable_policy", UNUSABLE_POLICIES))


def _parse_channels(value):
    """Normalise the channels field (string or list) to a validated list."""
    if value is None:
        items = []
    elif isinstance(value, str):
        items = [c.strip() for c in value.split(",") if c.strip()]
    else:
        items = [str(c).strip() for c in value if str(c).strip()]
    bad = [c for c in items if c not in CHANNEL_NAMES]
    if bad:
        raise ValueError(f"channels must be drawn from {CHANNEL_NAMES}, "
                         f"got unknown {bad}")
    # de-duplicate while keeping the canonical order
    return [c for c in CHANNEL_NAMES if c in items]


def filter_params(override=None):
    """Effective filter parameters: defaults <- override, validated.

    Unknown keys are ignored (forward compatibility). The choice parameters
    (``method``, ``geometry_mode``, ``orientation_model``,
    ``position_noise_model``, ``unusable_policy``) are checked against their option lists and
    ``channels`` against ``CHANNEL_NAMES``;
    numeric parameters are coerced (``window_size`` / ``poly_degree`` /
    ``refit_history_frames`` to int, the rest to float) and the booleans to ``bool``. A bad value raises
    ``ValueError``. ``channels`` is returned as a canonical comma string.
    """
    p = dict(DEFAULT_FILTER_PARAMS)
    p.update({k: v for k, v in (override or {}).items() if k in p})

    for key, options in _CHOICE_PARAMS:
        if p[key] not in options:
            raise ValueError(f"{key} must be one of {options}, got {p[key]!r}")
    channels = _parse_channels(p["channels"])
    p["channels"] = ",".join(channels)

    try:
        for k in _FLOAT_PARAMS:
            p[k] = float(p[k])
        for k in _INT_PARAMS:
            p[k] = int(p[k])
    except (TypeError, ValueError):
        raise ValueError(f"parameter {k!r} must be a number, got {p[k]!r}")
    for k in _BOOL_PARAMS:
        p[k] = bool(p[k])

    if p["dt_seconds"] <= 0:
        raise ValueError("dt_seconds must be > 0")
    if p["init_cov"] <= 0:
        raise ValueError("init_cov must be > 0")
    if p["unusable_noise_scale"] < 1:
        raise ValueError("unusable_noise_scale must be >= 1")
    for k in ("process_noise_pos", "process_noise_ang",
              "meas_noise_pos_m", "meas_noise_lateral_px", "meas_noise_ang_deg",
              "process_noise_geom", "meas_noise_geom"):
        if p[k] < 0:
            raise ValueError(f"{k} must be >= 0")
    if p["poly_degree"] < 1:
        raise ValueError("poly_degree must be >= 1")
    if p["refit_history_frames"] < 0:
        raise ValueError("refit_history_frames must be >= 0")
    if p["window_size"] <= p["poly_degree"]:
        raise ValueError("window_size must be greater than poly_degree "
                         "(need degree+1 points to fit)")
    return p


# --------------------------------------------------------------------------- #
# Time axis
# --------------------------------------------------------------------------- #
def frame_times(docs, params=None):
    """Per-frame time [s] of a scenario, starting at 0. Causal: frame i's time
    depends only on frames <= i.

    With ``use_timestamps`` on, frame i takes its own ``Time_stamp``
    (seconds; non-uniform frame rates are handled) on the clock of the first
    stamped frame, when the stamp is finite and later than frame i-1's time.
    Otherwise (no stamp, NaN, not increasing, or ``use_timestamps`` off) it
    is frame i-1's time + ``dt_seconds``. All frames stamped gives the stamps
    offset to 0; none gives the uniform ``dt_seconds`` grid.
    """
    p = filter_params(override=params)
    dt = p["dt_seconds"]
    out = np.zeros(len(docs))
    anchor = None                         # (time, stamp) of the first stamped frame
    for i, d in enumerate(docs):
        s = d.get("Time_stamp") if p["use_timestamps"] else None
        try:
            s = float(s) if s is not None else None
        except (TypeError, ValueError):
            s = None
        if s is not None and not np.isfinite(s):
            s = None
        step = 0.0 if i == 0 else out[i - 1] + dt
        if s is None:
            out[i] = step
        elif anchor is None:              # the stamp clock starts here
            out[i] = step
            anchor = (out[i], s)
        else:
            t = anchor[0] + (s - anchor[1])
            out[i] = t if t > out[i - 1] else step
    return out


# --------------------------------------------------------------------------- #
# Estimators. All causal: frame i uses only measurements at frames <= i, and
# frames before the first measurement get NaN (None for rotations) -- nothing
# from the future is held backwards.
# --------------------------------------------------------------------------- #
def _n_seen(n, idx_meas):
    """Number of measurements at frames <= i, for every frame i."""
    return np.searchsorted(idx_meas, np.arange(n), side="right")


def _interp_fill(t, idx_meas, vals_meas):
    """Causal forward-fill: value at ``i`` = the most recent measurement at an
    index ``<= i`` (NaN before the first one)."""
    vals = np.asarray(vals_meas, dtype=float)
    kk = _n_seen(len(t), idx_meas)
    out = np.full((len(t),) + vals.shape[1:], np.nan)
    seen = kk > 0
    out[seen] = vals[kk[seen] - 1]
    return out


def _poly_fill(t, idx_meas, vals_meas, window, degree, scale=None):
    """Causal trailing-window polynomial: at frame ``i`` fit the most recent
    ``window`` measurements at index ``<= i`` against time (degree
    ``min(degree, k-1)``) and evaluate/extrapolate at ``t[i]``. ``vals_meas``
    may be (k,) or (k, m) (each column fitted independently). ``scale`` is an
    optional per-measurement std multiplier (weighted least squares).
    """
    vals = np.asarray(vals_meas, dtype=float)
    wts = _weights(scale, len(vals))
    kk = _n_seen(len(t), idx_meas)
    out = np.full((len(t),) + vals.shape[1:], np.nan)
    tm = t[idx_meas]
    for i in range(len(t)):
        k = kk[i]
        if k == 0:
            continue
        lo = max(0, k - window)
        xs = tm[lo:k] - t[i]                    # evaluate at x = 0
        deg = min(degree, len(xs) - 1)
        out[i] = np.polyfit(xs, vals[lo:k], deg, w=wts[lo:k])[-1]
    return out


def _weights(scale, k):
    """Least-squares weights (1/std) from a per-measurement std multiplier."""
    if scale is None:
        return np.ones(k)
    return 1.0 / np.broadcast_to(np.asarray(scale, dtype=float), (k,))


def _fill_missing(primary, fallback):
    """``primary`` with its missing frames (NaN rows / None) taken from
    ``fallback``. Used to cover the causal warm-up before the first usable
    measurement with an estimate from all measured frames."""
    if isinstance(primary, list):
        return [a if a is not None else b for a, b in zip(primary, fallback)]
    out = np.array(primary, dtype=float, copy=True)
    miss = ~np.isfinite(out) if out.ndim == 1 else \
        ~np.all(np.isfinite(out), axis=1)
    out[miss] = np.asarray(fallback, dtype=float)[miss]
    return out


def _expanding_median(t, idx_meas, vals_meas):
    """Causal rigid-body estimate: value at ``i`` = median of the measurements
    at indices ``<= i`` (NaN before the first). Robust to outlier per-frame
    estimates and converges to the global median."""
    vals = np.asarray(vals_meas, dtype=float)
    med = np.array([np.median(vals[:k]) for k in range(1, len(vals) + 1)])
    kk = _n_seen(len(t), idx_meas)
    out = np.full(len(t), np.nan)
    seen = kk > 0
    out[seen] = med[kk[seen] - 1]
    return out


def _ca_matrices(dt, q):
    """(F, Q) for a 1-D constant-acceleration (white-noise-jerk) model."""
    F = np.array([[1.0, dt, 0.5 * dt * dt],
                  [0.0, 1.0, dt],
                  [0.0, 0.0, 1.0]])
    Q = q * np.array([[dt**5 / 20.0, dt**4 / 8.0, dt**3 / 6.0],
                      [dt**4 / 8.0,  dt**3 / 3.0, dt**2 / 2.0],
                      [dt**3 / 6.0,  dt**2 / 2.0, dt]])
    return F, Q


def _ca_block(dt, q, m, cache):
    """(F, Q) of the m-axis constant-acceleration model, state
    [position(m), rate(m), acceleration(m)]; cached per dt."""
    key = round(float(dt), 12)
    if key not in cache:
        F3, Q3 = _ca_matrices(dt, q)
        I = np.eye(m)
        cache[key] = (np.kron(F3, I), np.kron(Q3, I))
    return cache[key]


def _kf_update(x, P, z, R, m):
    """Kalman update of the leading ``m`` states (H = [I 0 0]), Joseph form."""
    S = P[:m, :m] + R
    K = np.linalg.solve(S, P[:m, :]).T          # P H^T S^-1 (P, S symmetric)
    x = x + K @ (z - x[:m])
    IKH = np.eye(len(x))
    IKH[:, :m] -= K
    P = IKH @ P @ IKH.T + K @ R @ K.T
    return x, P


def _ca_kalman(t, idx_meas, Z, R_meas, q, p0):
    """Causal forward constant-acceleration Kalman filter of an m-vector track.

    State [position, rate, acceleration] per axis, white-noise jerk of PSD
    ``q``. The filter starts AT the first measurement (position = that
    measurement with its own covariance ``R_meas[0]``, rate/acceleration 0
    with variance ``p0``), then predicts every frame and updates where a
    measurement exists (gap frames are predict-only). Every measurement is used
    exactly once; ``R_meas`` is (k, m, m), one covariance per measurement.
    Returns the (n, m) posterior positions, NaN before the first measurement.
    """
    Z = np.asarray(Z, dtype=float).reshape(len(idx_meas), -1)
    n, (k_tot, m) = len(t), Z.shape
    out = np.full((n, m), np.nan)
    if k_tot == 0:
        return out
    i0 = int(idx_meas[0])
    x = np.zeros(3 * m)
    x[:m] = Z[0]
    P = np.zeros((3 * m, 3 * m))
    P[:m, :m] = R_meas[0]
    P[m:, m:] = p0 * np.eye(2 * m)
    out[i0] = Z[0]
    k, cache = 1, {}
    for i in range(i0 + 1, n):
        F, Q = _ca_block(t[i] - t[i - 1], q, m, cache)
        x = F @ x
        P = F @ P @ F.T + Q
        if k < k_tot and idx_meas[k] == i:
            x, P = _kf_update(x, P, Z[k], R_meas[k], m)
            k += 1
        out[i] = x[:m]
    return out


def _kalman_1d(t, idx_meas, vals_meas, q, r, p0):
    """Scalar-channel ``_ca_kalman``; ``r`` is a variance (scalar or per meas)."""
    k = len(idx_meas)
    R = np.broadcast_to(np.maximum(np.asarray(r, dtype=float), 1e-12),
                        (k,)).reshape(k, 1, 1)
    return _ca_kalman(t, idx_meas, vals_meas, R, q, p0)[:, 0]


def _so3_kalman(t, idx_meas, rots, q, r, p0):
    """Causal constant-angular-acceleration Kalman filter on SO(3).

    Nominal state: orientation ``Rn``, body rate ``w`` and its derivative
    ``wd``; error state ``e = [dtheta, dw, dwd]`` with the true orientation
    ``Rn Exp(dtheta)`` (body-frame perturbation). Predict:
    ``Rn <- Rn Exp(phi)``, ``phi = w dt + wd dt^2/2``, ``w <- w + wd dt``; the
    error propagates with the constant-acceleration model, its attitude block
    rotated by ``Exp(-phi)``. Update: the innovation is the rotation vector
    ``Log(Rn^T R_meas)`` -- exact on the group, so no Euler wrap or gimbal lock
    -- with isotropic noise variance ``r`` [rad^2] (scalar or one per
    measurement). Starts at the first measurement; returns a list of
    Rotations, None before it.
    """
    n = len(t)
    out = [None] * n
    if len(idx_meas) == 0:
        return out
    rk = np.maximum(np.broadcast_to(np.asarray(r, dtype=float),
                                    (len(idx_meas),)), 1e-12)
    i0 = int(idx_meas[0])
    Rn = rots[0]
    w, wd = np.zeros(3), np.zeros(3)
    P = np.zeros((9, 9))
    P[:3, :3] = rk[0] * np.eye(3)
    P[3:, 3:] = p0 * np.eye(6)
    out[i0] = Rn
    k, cache = 1, {}
    for i in range(i0 + 1, n):
        dt = t[i] - t[i - 1]
        F, Q = _ca_block(dt, q, 3, cache)
        phi = w * dt + 0.5 * wd * dt * dt
        Rn = Rn * Rotation.from_rotvec(phi)
        w = w + wd * dt
        F = F.copy()
        F[:3, :3] = Rotation.from_rotvec(-phi).as_matrix()
        P = F @ P @ F.T + Q
        if k < len(idx_meas) and idx_meas[k] == i:
            y = (Rn.inv() * rots[k]).as_rotvec()
            dx, P = _kf_update(np.zeros(9), P, y, rk[k] * np.eye(3), 3)
            Rn = Rn * Rotation.from_rotvec(dx[:3])
            w, wd = w + dx[3:6], wd + dx[6:9]
            k += 1
        out[i] = Rn
    return out


def _so3_poly(t, idx_meas, rots, window, degree, scale=None):
    """Causal trailing-window polynomial on SO(3): the window's rotations are
    expressed as rotation vectors relative to the newest one, each component
    fitted against time (weighted by 1/``scale``) and extrapolated to
    ``t[i]``, then mapped back."""
    wts = _weights(scale, len(idx_meas))
    kk = _n_seen(len(t), idx_meas)
    out = [None] * len(t)
    tm = t[idx_meas]
    for i in range(len(t)):
        k = kk[i]
        if k == 0:
            continue
        lo = max(0, k - window)
        ref = rots[k - 1]
        rv = (ref.inv() * rots[lo:k]).as_rotvec().reshape(-1, 3)
        xs = tm[lo:k] - t[i]
        deg = min(degree, len(xs) - 1)
        out[i] = ref * Rotation.from_rotvec(
            np.polyfit(xs, rv, deg, w=wts[lo:k])[-1])
    return out


def _so3_fill(t, idx_meas, rots):
    """Causal hold of the most recent measured rotation (None before any)."""
    kk = _n_seen(len(t), idx_meas)
    return [rots[k - 1] if k else None for k in kk]


def _apply_method(t, idx_meas, vals_meas, p, q, r, scale=None):
    """Causal scalar estimator chosen by ``p['method']``: forward Kalman
    (process noise ``q``, measurement variance ``r``) or trailing-window
    polynomial. ``scale`` is an optional per-measurement std multiplier."""
    s = np.ones(len(idx_meas)) if scale is None else np.asarray(scale, float)
    if p["method"] == "kalman":
        return _kalman_1d(t, idx_meas, vals_meas, q, np.asarray(r) * s**2,
                          p["init_cov"])
    return _poly_fill(t, idx_meas, vals_meas, p["window_size"],
                      p["poly_degree"], s)


# --------------------------------------------------------------------------- #
# Pose <-> keypoints
# --------------------------------------------------------------------------- #
def keypoints_from_rotation(center, R, body_len, wing_span, cross):
    """The four keypoints of a rigid aircraft from its body rotation ``R``
    (columns: wing x left->right, body y tail->nose, up z) and geometry.

    Nose/tail sit symmetrically about ``center`` along the body axis; the wings
    cross the body at the ``cross`` fraction (0 = tail, 1 = nose) of its length
    and extend +-wing_span/2 from there along the wing axis.
    Returns (P1_tail, P2_nose, P3_left_wing, P4_right_wing).
    """
    R = np.asarray(R, dtype=float)
    x_axis, y_axis = R[:, 0], R[:, 1]
    center = np.asarray(center, dtype=float)
    P1 = center - 0.5 * body_len * y_axis
    P2 = center + 0.5 * body_len * y_axis
    wing_mid = P1 + cross * (P2 - P1)
    P3 = wing_mid - 0.5 * wing_span * x_axis
    P4 = wing_mid + 0.5 * wing_span * x_axis
    return P1, P2, P3, P4


def rebuild_keypoints(center, ypr_rad, body_len, wing_span, cross):
    """Inverse of ``reconstruction_utils.compute_6dof``: the four keypoints of a
    rigid aircraft from its pose and geometry (solver / camera frame).

    ``ypr_rad`` is (yaw, pitch, roll) in radians in ``compute_6dof``'s
    convention (``R = Rz(yaw) Rx(pitch) Ry(roll)``, see
    ``reconstruction_utils.rotation_from_ypr``). See
    ``keypoints_from_rotation`` for the layout.
    """
    R = ru.rotation_from_ypr(*ypr_rad)
    return keypoints_from_rotation(center, R, body_len, wing_span, cross)


def _measured_stats(doc):
    """Accepted-frame pose+geometry (solver frame), or None for a gap frame.

    A frame is a gap when it has no full Computed body+wings solution or the
    ``joint constrained`` solver rejected it.
    """
    if (doc.get("Rejection") or {}).get("reject"):
        return None
    st = algo.aircraft_stats(doc, "Computed")
    if st is None or "ypr" not in st:
        return None
    return st


def _tracks_wing_center(docs):
    """True when the scenario's range measures the wings' crossing point. The
    first frame's ``Range_reference`` decides (default body centre): it is
    known when filtering starts, and the tracked point must stay the same for
    the whole run (each frame's measurement is converted to it)."""
    return bool(docs) and algo.range_reference(
        docs[0], {"range_reference": "auto"}) == "wing_center"


def _ref_offset(body_len, cross, R):
    """Body centre -> wings' crossing on the body axis (``keypoints_from_rotation``
    layout)."""
    return (cross - 0.5) * body_len * np.asarray(R, dtype=float)[:, 1]


def _usable_flags(doc):
    """The solver's per-output usable flags (all True when not reported)."""
    u = (doc.get("Rejection") or {}).get("usable") or {}
    return {k: bool(u.get(k, True))
            for k in ("position", "rotation", "L1", "L2", "alpha")}


def _position_cov(xyz, doc, p):
    """3x3 measurement covariance of a frame's body-centre position.

    "isotropic": ``meas_noise_pos_m**2 I``. "los": ``meas_noise_pos_m`` along
    the line of sight (the range error dominates there) and
    ``meas_noise_lateral_px`` pixels -- converted to metres at the frame's
    range -- across it (the image fixes the bearing far more tightly).
    """
    s_al = p["meas_noise_pos_m"]
    if p["position_noise_model"] == "isotropic":
        return (max(s_al, 1e-6) ** 2) * np.eye(3)
    rng = float(np.linalg.norm(xyz))
    fx, fy, _, _ = aio.camera_intrinsics(doc["Camera_parameters"])
    s_lat = p["meas_noise_lateral_px"] * rng / (0.5 * (fx + fy))
    u = np.asarray(xyz, dtype=float) / max(rng, 1e-12)
    uu = np.outer(u, u)
    return (max(s_al, 1e-6) ** 2) * uu + (max(s_lat, 1e-6) ** 2) * (np.eye(3) - uu)


def _filter_position(t, idx, xyz, covs, channels, p, scale=None):
    """(n, 3) filtered body centre. All three axes selected -> one 3-D filter
    with the full per-frame covariance; a partial selection -> independent
    per-axis filters (variance = that axis' diagonal); unselected -> hold.
    ``scale`` is an optional per-measurement std multiplier."""
    s = np.ones(len(idx)) if scale is None else np.asarray(scale, float)
    sel = [j for j, c in enumerate(("x", "y", "z")) if c in channels]
    if len(sel) == 3:
        if p["method"] == "kalman":
            return _ca_kalman(t, idx, xyz, covs * (s**2)[:, None, None],
                              p["process_noise_pos"], p["init_cov"])
        return _poly_fill(t, idx, xyz, p["window_size"], p["poly_degree"], s)
    out = _interp_fill(t, idx, xyz)
    for j in sel:
        out[:, j] = _apply_method(t, idx, xyz[:, j], p, p["process_noise_pos"],
                                  covs[:, j, j], s)
    return out


def _filter_rotation(t, idx, rots, channels, p, scale=None):
    """Filtered orientation per frame (list of Rotations / None).

    ``orientation_model == "so3"`` with all of yaw/pitch/roll selected filters
    the rotation on SO(3); none selected holds the last measurement; otherwise
    (the "euler" model or a partial selection) the selected Euler angles are
    filtered independently (unwrapped when ``angle_unwrap``) and the rest held.
    ``scale`` is an optional per-measurement std multiplier.
    """
    s = np.ones(len(idx)) if scale is None else np.asarray(scale, float)
    ang = [c for c in ("yaw", "pitch", "roll") if c in channels]
    if not ang:
        return _so3_fill(t, idx, rots)
    r = np.deg2rad(p["meas_noise_ang_deg"]) ** 2
    if p["orientation_model"] == "so3" and len(ang) == 3:
        if p["method"] == "kalman":
            return _so3_kalman(t, idx, rots, p["process_noise_ang"], r * s**2,
                               p["init_cov"])
        return _so3_poly(t, idx, rots, p["window_size"], p["poly_degree"], s)
    ypr = np.array([ru.ypr_from_rotation(R) for R in rots.as_matrix()])
    if p["angle_unwrap"]:
        ypr = np.unwrap(ypr, axis=0)
    out = _interp_fill(t, idx, ypr)
    for j, c in enumerate(("yaw", "pitch", "roll")):
        if c in ang:
            out[:, j] = _apply_method(t, idx, ypr[:, j], p,
                                      p["process_noise_ang"], r, s)
    return [None if not np.all(np.isfinite(a))
            else Rotation.from_matrix(ru.rotation_from_ypr(*a)) for a in out]


# --------------------------------------------------------------------------- #
# Scenario pipeline
# --------------------------------------------------------------------------- #
def stabilize_rotations_from_docs(docs):
    """Per-frame camera->world rotations from each doc's ``Gimbal_pose``, or None.

    Returns a list (one entry per doc: a 3x3 rotation, or ``None`` for a frame
    with no gimbal pose) to pass as ``filter_scenario``'s ``stabilize_rotations``.
    Returns ``None`` when no frame carries a gimbal pose, so the caller falls back
    to plain camera-frame filtering.
    """
    rots = []
    any_pose = False
    for doc in docs:
        gp = doc.get("Gimbal_pose")
        if gp is None:
            rots.append(None)
            continue
        any_pose = True
        rots.append(ru.stabilizer_rotation(
            gp.get("azimute", 0.0), gp.get("altitude", 0.0), gp.get("roll", 0.0)))
    return rots if any_pose else None


def filter_scenario(docs, params=None, stabilize_rotations=None):
    """Filter the per-frame poses of a scenario; return one block per frame.

    ``docs`` is the scenario's list of per-frame documents (each already solved,
    so it carries a Computed solution or a Rejection). For every frame a
    ``doc["Filtered"]`` block is written (and the same block returned in order):

        {source, xyz, ypr_deg, coords_3d, coords_2d}

    where ``coords_3d`` are the rebuilt keypoints in the solver (camera) frame,
    ``coords_2d`` their pixel reprojections (``None`` when reprojection is off or
    a point is behind the camera) and ``source`` is ``"measured"`` for an accepted
    frame or ``"predicted"`` for a filled gap. ``ypr_deg`` is reported in
    ``compute_6dof``'s convention. A frame with no estimate yet (before the
    first usable measurement of every quantity -- the filter is causal) or a
    gap with ``fill_rejected`` off gets ``doc["Filtered"] = None``. Raw
    ``Computed`` data is never modified.

    ``stabilize_rotations`` optionally stabilizes a re-pointing (gimbal / lock-
    delta) camera: a length-``n`` list of 3x3 rotations (or ``None`` per frame) that
    map each frame's camera coordinates to a fixed world-oriented frame (see
    ``reconstruction_utils.stabilizer_rotation``). Measurements are filtered in that
    frame -- where a world-smooth track really is smooth -- and the result mapped
    back, so the output contract is unchanged. ``None`` (default) filters in the
    camera frame exactly as before.
    """
    p = filter_params(override=params)
    n = len(docs)
    stab = stabilize_rotations

    def _stab(i):
        """Frame ``i``'s camera->world rotation, or None when not stabilizing."""
        if stab is None or i >= len(stab):
            return None
        return None if stab[i] is None else np.asarray(stab[i], float)
    results = [None] * n
    for d in docs:
        d["Filtered"] = None
    if n == 0:
        return results

    channels = set(_parse_channels(p["channels"]))
    t = frame_times(docs, p)

    # --- 1. extract per-frame measurements (solver frame) ------------------ #
    meas_mask = np.zeros(n, dtype=bool)
    use = {k: np.zeros(n, dtype=bool) for k in ("position", "rotation",
                                                "L1", "L2", "alpha")}
    # The tracked point is the one the range measures (``Range_reference``):
    # the body centre, or the wings' crossing on the body axis. Nose-on, the
    # body centre's along-LOS position depends on the unobservable L1 / alpha,
    # while the range-reference point is measured directly.
    track_wing = _tracks_wing_center(docs)
    xyz = np.full((n, 3), np.nan)
    covs = np.zeros((n, 3, 3))
    Rm = np.tile(np.eye(3), (n, 1, 1))
    geom = {g: np.full(n, np.nan) for g in GEOM_CHANNELS}
    for i, doc in enumerate(docs):
        st = _measured_stats(doc)
        if st is None:
            continue
        meas_mask[i] = True
        for k, v in _usable_flags(doc).items():
            use[k][i] = v
        R_cam = np.asarray(st["R"], float)
        geom["body_len"][i] = st["body_len"]
        geom["wing_span"][i] = st.get("wing_span", 0.0)
        geom["cross"][i] = st.get("cross", 0.5)
        # Tracked point and pose in the camera frame; then (optionally) rotate
        # both into the stabilized frame. _position_cov is computed on the
        # stabilized xyz, which gives exactly the rotated LOS covariance.
        xyz_cam = np.asarray(st["xyz"], float) + (
            _ref_offset(geom["body_len"][i], geom["cross"][i], R_cam)
            if track_wing else 0.0)
        Mi = _stab(i)
        if Mi is not None:
            Rm[i] = Mi @ R_cam
            xyz[i] = Mi @ xyz_cam
        else:
            Rm[i] = R_cam
            xyz[i] = xyz_cam
        covs[i] = _position_cov(xyz[i], doc, p)

    if not meas_mask.any():              # nothing to filter
        return results

    # --- 2. position and orientation ---------------------------------------- #
    policy = p["unusable_policy"]
    i_meas = np.where(meas_mask)[0]

    def _frames(key):
        """(frame indices, per-frame std multiplier) feeding a channel."""
        if policy == "exclude":
            idx = np.where(use[key])[0]
            return idx, np.ones(idx.size)
        if policy == "ignore":
            return i_meas, np.ones(i_meas.size)
        return i_meas, np.where(use[key][i_meas], 1.0,
                                p["unusable_noise_scale"])

    ip, sp = _frames("position")
    center = (_filter_position(t, ip, xyz[ip], covs[ip], channels, p, sp)
              if ip.size else np.full((n, 3), np.nan))
    ir, sr = _frames("rotation")
    rot = (_filter_rotation(t, ir, Rotation.from_matrix(Rm[ir]), channels, p,
                            sr) if ir.size else [None] * n)

    # --- 3. geometry (BodyLength/WingsSpan/Alpha): rigid body -> constant --- #
    # The robust geometry estimates (constant / per_frame) cannot down-weight,
    # so under "downweight" (and "exclude") they use the usable frames, and
    # every frame before the first usable one takes the estimate from all
    # measured frames so far -- causal: nothing waits for a future frame.
    gmode = p["geometry_mode"]
    geom_full = {}
    for g in GEOM_CHANNELS:
        key = _GEOM_USABLE[g]
        if gmode == "filter":
            ig, sg = _frames(key)

            def est(idx, scale):
                if idx.size == 0:
                    return np.full(n, np.nan)
                return _apply_method(t, idx, geom[g][idx], p,
                                     p["process_noise_geom"],
                                     p["meas_noise_geom"] ** 2, scale)
            geom_full[g] = est(ig, sg)
            if policy == "exclude":
                geom_full[g] = _fill_missing(geom_full[g],
                                             est(i_meas, None))
            continue
        fn = _expanding_median if gmode == "constant" else _interp_fill
        iu = i_meas if policy == "ignore" else np.where(use[key])[0]
        geom_full[g] = fn(t, iu, geom[g][iu])
        if policy != "ignore":
            geom_full[g] = _fill_missing(geom_full[g],
                                         fn(t, i_meas, geom[g][i_meas]))

    # --- 4+5. rebuild keypoints and reproject ------------------------------ #
    for i, doc in enumerate(docs):
        if not meas_mask[i] and not p["fill_rejected"]:
            continue
        gi = [geom_full[g][i] for g in GEOM_CHANNELS]
        if rot[i] is None or not np.all(np.isfinite(center[i])) \
                or not np.all(np.isfinite(gi)):
            continue                     # no estimate yet (causal warm-up)
        R = rot[i].as_matrix()
        c = center[i]
        Mi = _stab(i)
        if Mi is not None:               # stabilized frame -> camera frame
            R = Mi.T @ R
            c = Mi.T @ c
        if track_wing:                   # tracked point -> body centre
            c = c - _ref_offset(gi[0], gi[2], R)
        center[i] = c                    # report the body centre (camera frame)
        P = keypoints_from_rotation(c, R, *gi)

        coords_3d = {name: [float(v) for v in Pk]
                     for name, Pk in zip(aio.KEYPOINTS_3D, P)}
        coords_2d = {name: None for name in aio.KEYPOINTS_2D}
        if p["reproject_update_results"]:
            fx, fy, cx, cy = aio.camera_intrinsics(doc["Camera_parameters"])
            for name3d, name2d, Pk in zip(aio.KEYPOINTS_3D, aio.KEYPOINTS_2D, P):
                if Pk[2] > 1e-9:
                    px = aio.project_pixel(Pk, fx, fy, cx, cy)
                    coords_2d[name2d] = [float(px[0]), float(px[1])]

        block = {
            "source": "measured" if meas_mask[i] else "predicted",
            "xyz": [float(c) for c in center[i]],
            "ypr_deg": [float(a) for a in np.rad2deg(ru.ypr_from_rotation(R))],
            "coords_3d": coords_3d,
            "coords_2d": coords_2d,
        }
        doc["Filtered"] = block
        results[i] = block
    return results
