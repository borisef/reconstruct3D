"""Temporal trajectory filtering for multi-frame aircraft scenarios.

The per-frame solver (``main.solve_document``) reconstructs the aircraft 6-DOF
pose (x, y, z, yaw, pitch, roll) independently for every frame, so the resulting
trajectory is jittery and some frames are rejected (``doc["Rejection"]["reject"]``
leaves a ``null`` Computed solution -- a gap). This module treats the scenario as
a single rigid body in smooth motion and post-processes that sequence:

    1. Extract each accepted frame's pose (+ aircraft geometry) in the solver's
       camera frame.  The camera is static at the origin, so the camera frame IS
       the world frame -- a constant velocity / constant acceleration model
       applies directly, no extrinsics inversion needed.
    2. Filter each pose channel over the frame sequence, predicting through the
       rejected frames to fill the gaps.  All estimators are CAUSAL (forward-only:
       frame i uses only frames <= i), as a live tracker would be.  Two choices:
         * ``kalman`` -- a per-channel constant-acceleration forward Kalman filter
           (predict-only on gap frames; no backward smoothing).
         * ``poly``   -- a trailing-window degree-N polynomial fit (the paper's
           "power-2 polynom with N-frame window"), extrapolated to each frame.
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


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
METHOD_OPTIONS = ["kalman", "poly"]
# How the rigid-body dimensions (body length, wing span, cross/alpha) are treated
# over the track: a single robust value (rigid), the same temporal filter as the
# pose, or the raw per-frame estimate (gaps forward-filled). All three are causal.
GEOMETRY_MODES = ["constant", "filter", "per_frame"]
CHANNEL_NAMES = ["x", "y", "z", "yaw", "pitch", "roll"]
GEOM_CHANNELS = ["body_len", "wing_span", "cross"]
_POS_CHANNELS = {"x", "y", "z"}
_ANG_CHANNELS = {"yaw", "pitch", "roll"}

DEFAULT_FILTER_PARAMS = {
    "method": "kalman",             # see METHOD_OPTIONS
    "dt_seconds": 1.0,              # frame time step (uniform)
    "channels": "x,y,z,yaw,pitch,roll",   # which channels the model filters
    # Kalman (constant-acceleration / white-noise-jerk model):
    "process_noise_pos": 1.0,       # jerk PSD for x/y/z  (m^2/s^5 scale)
    "process_noise_ang": 1.0,       # jerk PSD for angles (rad^2/s^5 scale)
    "meas_noise_pos_m": 2.0,        # per-frame position std (m)
    "meas_noise_ang_deg": 5.0,      # per-frame angle std (deg)
    "init_cov": 100.0,              # initial state covariance scale
    # Polynomial sliding window:
    "window_size": 5,               # N frames in the sliding window
    "poly_degree": 2,               # polynomial degree (2 = const acceleration)
    # Geometry (BodyLength/WingsSpan/Alpha): rigid aircraft -> constant by default.
    "geometry_mode": "constant",    # see GEOMETRY_MODES
    "process_noise_geom": 0.01,     # jerk PSD for geometry (filter mode, kalman)
    "meas_noise_geom": 1.0,         # per-frame geometry std (filter mode, kalman)
    # Behaviour:
    "fill_rejected": True,          # predict a pose for rejected/missing frames
    "angle_unwrap": True,           # unwrap yaw/pitch/roll before filtering
    "reproject_update_results": True,   # reproject filtered 3D to pixels
}

_FLOAT_PARAMS = ("dt_seconds", "process_noise_pos", "process_noise_ang",
                 "meas_noise_pos_m", "meas_noise_ang_deg", "init_cov",
                 "process_noise_geom", "meas_noise_geom")
_INT_PARAMS = ("window_size", "poly_degree")
_BOOL_PARAMS = ("fill_rejected", "angle_unwrap", "reproject_update_results")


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

    Unknown keys are ignored (forward compatibility). ``method`` is checked
    against ``METHOD_OPTIONS`` and ``channels`` against ``CHANNEL_NAMES``;
    numeric parameters are coerced (``window_size`` / ``poly_degree`` to int,
    the rest to float) and the booleans to ``bool``. A bad value raises
    ``ValueError``. ``channels`` is returned as a canonical comma string.
    """
    p = dict(DEFAULT_FILTER_PARAMS)
    p.update({k: v for k, v in (override or {}).items() if k in p})

    if p["method"] not in METHOD_OPTIONS:
        raise ValueError(f"method must be one of {METHOD_OPTIONS}, "
                         f"got {p['method']!r}")
    if p["geometry_mode"] not in GEOMETRY_MODES:
        raise ValueError(f"geometry_mode must be one of {GEOMETRY_MODES}, "
                         f"got {p['geometry_mode']!r}")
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
    for k in ("process_noise_pos", "process_noise_ang",
              "meas_noise_pos_m", "meas_noise_ang_deg",
              "process_noise_geom", "meas_noise_geom"):
        if p[k] < 0:
            raise ValueError(f"{k} must be >= 0")
    if p["poly_degree"] < 1:
        raise ValueError("poly_degree must be >= 1")
    if p["window_size"] <= p["poly_degree"]:
        raise ValueError("window_size must be greater than poly_degree "
                         "(need degree+1 points to fit)")
    return p


# --------------------------------------------------------------------------- #
# Per-channel estimators
# --------------------------------------------------------------------------- #
def _interp_fill(n, idx_meas, vals_meas):
    """Causal forward-fill: value at ``i`` = the most recent accepted value at an
    index ``<= i``. Before the first accepted frame the first value is held
    (unavoidable warm-up). No future frame influences an earlier one.
    """
    out = np.empty(n)
    k, last = 0, float(vals_meas[0])
    for i in range(n):
        while k < len(idx_meas) and idx_meas[k] <= i:
            last = float(vals_meas[k])
            k += 1
        out[i] = last
    return out


def _poly_fill(n, idx_meas, vals_meas, window, degree):
    """Causal trailing-window polynomial: at frame ``i`` fit the most recent
    ``window`` accepted frames with index ``<= i`` (degree ``min(degree, k-1)``)
    and evaluate/extrapolate at ``i``. Before the first accepted frame the first
    value is held. Only past/current data is used.
    """
    out = np.empty(n)
    k = 0                                   # accepted frames with index <= i
    for i in range(n):
        while k < len(idx_meas) and idx_meas[k] <= i:
            k += 1
        if k == 0:                          # no data yet -> warm-up hold
            out[i] = float(vals_meas[0])
            continue
        lo = max(0, k - window)
        xs, ys = idx_meas[lo:k], vals_meas[lo:k]
        deg = min(degree, len(xs) - 1)
        out[i] = float(np.polyval(np.polyfit(xs, ys, deg), i))
    return out


def _expanding_median(n, idx_meas, vals_meas):
    """Causal rigid-body estimate: value at ``i`` = median of the accepted values
    at indices ``<= i`` (the first value before any data). Robust to outlier
    per-frame estimates and converges to the global median."""
    out = np.empty(n)
    k = 0
    for i in range(n):
        while k < len(idx_meas) and idx_meas[k] <= i:
            k += 1
        out[i] = float(np.median(vals_meas[:k])) if k else float(vals_meas[0])
    return out


def _apply_method(n, idx_meas, vals_meas, p, q, r):
    """Causal estimator chosen by ``p['method']``: forward Kalman (process noise
    ``q``, measurement variance ``r``) or trailing-window polynomial."""
    if p["method"] == "kalman":
        return _kalman_smooth(n, idx_meas, vals_meas, p["dt_seconds"], q, r,
                              p["init_cov"])
    return _poly_fill(n, idx_meas, vals_meas, p["window_size"], p["poly_degree"])


def _ca_matrices(dt, q):
    """(F, Q) for a 1-D constant-acceleration (white-noise-jerk) model."""
    F = np.array([[1.0, dt, 0.5 * dt * dt],
                  [0.0, 1.0, dt],
                  [0.0, 0.0, 1.0]])
    Q = q * np.array([[dt**5 / 20.0, dt**4 / 8.0, dt**3 / 6.0],
                      [dt**4 / 8.0,  dt**3 / 3.0, dt**2 / 2.0],
                      [dt**3 / 6.0,  dt**2 / 2.0, dt]])
    return F, Q


def _kalman_smooth(n, idx_meas, vals_meas, dt, q, r, p0):
    """Causal forward Kalman estimate of a constant-acceleration track.

    A forward Kalman filter: predict every frame, update only where a measurement
    exists (gap frames are predict-only -- the prediction fills them from the
    past). Returns the filtered posterior position per frame. Forward-only, so no
    frame uses data from a later frame (no RTS backward smoothing).
    """
    F, Q = _ca_matrices(dt, q)
    H = np.array([[1.0, 0.0, 0.0]])
    R = np.array([[max(r, 1e-12)]])
    meas = {int(i): float(v) for i, v in zip(idx_meas, vals_meas)}

    x = np.array([vals_meas[0], 0.0, 0.0])
    P = p0 * np.eye(3)
    out = np.empty(n)
    for i in range(n):
        if i > 0:                       # predict from the previous posterior
            x = F @ x
            P = F @ P @ F.T + Q
        if i in meas:                   # update with the current measurement
            y = meas[i] - (H @ x)[0]
            S = H @ P @ H.T + R
            K = (P @ H.T) @ np.linalg.inv(S)
            x = x + (K @ np.array([y]))
            P = (np.eye(3) - K @ H) @ P
        out[i] = x[0]
    return out


# --------------------------------------------------------------------------- #
# Pose <-> keypoints
# --------------------------------------------------------------------------- #
def rebuild_keypoints(center, ypr_rad, body_len, wing_span, cross):
    """Inverse of ``reconstruction_utils.compute_6dof``: the four keypoints of a
    rigid aircraft from its pose and geometry (solver / camera frame).

    ``ypr_rad`` is (yaw, pitch, roll) in radians; the rotation is rebuilt with the
    ZYX convention that matches ``compute_6dof``'s Euler formulas. Nose/tail sit
    symmetrically about ``center`` along the body axis (column 1 of R, tail->nose);
    the wings straddle the body at the ``cross`` fraction along the wing axis
    (column 0, left->right). Returns (P1_tail, P2_nose, P3_left_wing, P4_right_wing).
    """
    yaw, pitch, roll = ypr_rad
    R = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
    x_axis = R[:, 0]            # left -> right wing
    y_axis = R[:, 1]           # tail -> nose
    center = np.asarray(center, dtype=float)

    P1 = center - 0.5 * body_len * y_axis
    P2 = center + 0.5 * body_len * y_axis
    wing_mid = P1 + cross * (P2 - P1)
    P3 = wing_mid - 0.5 * wing_span * x_axis
    P4 = wing_mid + 0.5 * wing_span * x_axis
    return P1, P2, P3, P4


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


# --------------------------------------------------------------------------- #
# Scenario pipeline
# --------------------------------------------------------------------------- #
def filter_scenario(docs, params=None):
    """Filter the per-frame poses of a scenario; return one block per frame.

    ``docs`` is the scenario's list of per-frame documents (each already solved,
    so it carries a Computed solution or a Rejection). For every frame a
    ``doc["Filtered"]`` block is written (and the same block returned in order):

        {source, xyz, ypr_deg, coords_3d, coords_2d}

    where ``coords_3d`` are the rebuilt keypoints in the solver (camera) frame,
    ``coords_2d`` their pixel reprojections (``None`` when reprojection is off or
    a point is behind the camera) and ``source`` is ``"measured"`` for an accepted
    frame or ``"predicted"`` for a filled gap. A frame with no usable fill gets
    ``doc["Filtered"] = None``. Raw ``Computed`` data is never modified.
    """
    p = filter_params(override=params)
    n = len(docs)
    results = [None] * n
    for d in docs:
        d["Filtered"] = None
    if n == 0:
        return results

    channels = set(_parse_channels(p["channels"]))

    # --- 1. extract per-frame measurements (solver frame) ------------------ #
    meas_mask = np.zeros(n, dtype=bool)
    chan = {c: np.full(n, np.nan) for c in CHANNEL_NAMES}
    geom = {g: np.full(n, np.nan) for g in ("body_len", "wing_span", "cross")}
    for i, doc in enumerate(docs):
        st = _measured_stats(doc)
        if st is None:
            continue
        meas_mask[i] = True
        chan["x"][i], chan["y"][i], chan["z"][i] = st["xyz"]
        yaw, pitch, roll = np.deg2rad(st["ypr"])
        chan["yaw"][i], chan["pitch"][i], chan["roll"][i] = yaw, pitch, roll
        geom["body_len"][i] = st["body_len"]
        geom["wing_span"][i] = st.get("wing_span", 0.0)
        geom["cross"][i] = st.get("cross", 0.5)

    idx_meas = np.where(meas_mask)[0]
    if idx_meas.size == 0:              # nothing to filter
        return results

    # --- 2. unwrap angles over the measured samples ------------------------ #
    if p["angle_unwrap"]:
        for c in _ANG_CHANNELS:
            chan[c][idx_meas] = np.unwrap(chan[c][idx_meas])

    # --- geometry (BodyLength/WingsSpan/Alpha): rigid body -> constant default #
    gmode = p["geometry_mode"]
    geom_full = {}
    for g in GEOM_CHANNELS:
        gvals = geom[g][idx_meas]
        if gmode == "constant":
            geom_full[g] = _expanding_median(n, idx_meas, gvals)
        elif gmode == "filter":
            geom_full[g] = _apply_method(n, idx_meas, gvals, p,
                                         p["process_noise_geom"],
                                         p["meas_noise_geom"] ** 2)
        else:                                   # per_frame: causal forward-fill
            geom_full[g] = _interp_fill(n, idx_meas, gvals)

    # --- 3. filter / fill each pose channel -------------------------------- #
    out = {}
    for c in CHANNEL_NAMES:
        vals = chan[c][idx_meas]
        if c in channels:
            q = p["process_noise_pos"] if c in _POS_CHANNELS \
                else p["process_noise_ang"]
            r = (p["meas_noise_pos_m"] ** 2 if c in _POS_CHANNELS
                 else np.deg2rad(p["meas_noise_ang_deg"]) ** 2)
            out[c] = _apply_method(n, idx_meas, vals, p, q, r)
        else:
            out[c] = _interp_fill(n, idx_meas, vals)

    # --- 4+5. rebuild keypoints and reproject ------------------------------ #
    for i, doc in enumerate(docs):
        if not meas_mask[i] and not p["fill_rejected"]:
            continue
        center = np.array([out["x"][i], out["y"][i], out["z"][i]])
        ypr_rad = (out["yaw"][i], out["pitch"][i], out["roll"][i])
        P = rebuild_keypoints(center, ypr_rad, geom_full["body_len"][i],
                              geom_full["wing_span"][i], geom_full["cross"][i])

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
            "xyz": [float(center[0]), float(center[1]), float(center[2])],
            "ypr_deg": [float(np.rad2deg(out["yaw"][i])),
                        float(np.rad2deg(out["pitch"][i])),
                        float(np.rad2deg(out["roll"][i]))],
            "coords_3d": coords_3d,
            "coords_2d": coords_2d,
        }
        doc["Filtered"] = block
        results[i] = block
    return results
