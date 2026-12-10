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
       rejected frames to fill the gaps.  Two interchangeable estimators:
         * ``kalman`` -- a per-channel constant-acceleration Kalman filter with a
           Rauch-Tung-Striebel smoother (predict-only on gap frames).
         * ``poly``   -- a sliding-window degree-N polynomial fit (the paper's
           "power-2 polynom with N-frame window"), evaluated per frame.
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
CHANNEL_NAMES = ["x", "y", "z", "yaw", "pitch", "roll"]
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
    # Behaviour:
    "fill_rejected": True,          # predict a pose for rejected/missing frames
    "angle_unwrap": True,           # unwrap yaw/pitch/roll before filtering
    "reproject_update_results": True,   # reproject filtered 3D to pixels
}

_FLOAT_PARAMS = ("dt_seconds", "process_noise_pos", "process_noise_ang",
                 "meas_noise_pos_m", "meas_noise_ang_deg", "init_cov")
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
              "meas_noise_pos_m", "meas_noise_ang_deg"):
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
    """Linear interpolation over the measured frames (ends held = clamped)."""
    if len(idx_meas) == 1:
        return np.full(n, float(vals_meas[0]))
    return np.interp(np.arange(n), idx_meas, vals_meas)


def _poly_fill(n, idx_meas, vals_meas, window, degree):
    """Per-frame value from a degree-``degree`` fit of the nearest ``window``
    measured frames (smooths accepted frames, inter/extrapolates the gaps).
    """
    out = np.empty(n)
    order = np.argsort(np.abs(idx_meas[None, :] - np.arange(n)[:, None]), axis=1)
    for i in range(n):
        take = idx_meas[order[i][:window]]
        deg = min(degree, len(take) - 1)
        coeffs = np.polyfit(take, vals_meas[order[i][:window]], deg)
        out[i] = np.polyval(coeffs, i)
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


def _kalman_smooth(n, idx_meas, vals_meas, dt, q, r, p0):
    """RTS-smoothed position estimate of a constant-acceleration track.

    Runs a forward Kalman filter (predict every frame, update only where a
    measurement exists -- gap frames are predict-only) followed by a
    Rauch-Tung-Striebel backward smoother; returns the smoothed position per
    frame.
    """
    F, Q = _ca_matrices(dt, q)
    H = np.array([[1.0, 0.0, 0.0]])
    R = np.array([[max(r, 1e-12)]])
    meas = {int(i): float(v) for i, v in zip(idx_meas, vals_meas)}

    x = np.array([vals_meas[0], 0.0, 0.0])
    P = p0 * np.eye(3)

    xf = np.zeros((n, 3))        # filtered (posterior) state
    Pf = np.zeros((n, 3, 3))
    xp = np.zeros((n, 3))        # predicted (prior) state
    Pp = np.zeros((n, 3, 3))

    for i in range(n):
        if i == 0:
            xp[i], Pp[i] = x, P
        else:
            xp[i] = F @ xf[i - 1]
            Pp[i] = F @ Pf[i - 1] @ F.T + Q
        x, P = xp[i].copy(), Pp[i].copy()
        if i in meas:
            y = meas[i] - (H @ x)[0]
            S = H @ P @ H.T + R
            K = (P @ H.T) @ np.linalg.inv(S)
            x = x + (K @ np.array([y]))
            P = (np.eye(3) - K @ H) @ P
        xf[i], Pf[i] = x, P

    # Rauch-Tung-Striebel backward pass.
    xs = xf.copy()
    Ps = Pf.copy()
    for i in range(n - 2, -1, -1):
        C = Pf[i] @ F.T @ np.linalg.inv(Pp[i + 1])
        xs[i] = xf[i] + C @ (xs[i + 1] - xp[i + 1])
        Ps[i] = Pf[i] + C @ (Ps[i + 1] - Pp[i + 1]) @ C.T
    return xs[:, 0]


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

    # geometry is carried (interpolated), never run through the motion model
    geom_full = {g: _interp_fill(n, idx_meas, geom[g][idx_meas]) for g in geom}

    # --- 3. filter / fill each channel ------------------------------------- #
    out = {}
    for c in CHANNEL_NAMES:
        vals = chan[c][idx_meas]
        if c in channels:
            if p["method"] == "kalman":
                q = p["process_noise_pos"] if c in _POS_CHANNELS \
                    else p["process_noise_ang"]
                r = (p["meas_noise_pos_m"] ** 2 if c in _POS_CHANNELS
                     else np.deg2rad(p["meas_noise_ang_deg"]) ** 2)
                out[c] = _kalman_smooth(n, idx_meas, vals, p["dt_seconds"],
                                        q, r, p["init_cov"])
            else:
                out[c] = _poly_fill(n, idx_meas, vals,
                                    p["window_size"], p["poly_degree"])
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
