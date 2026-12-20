"""Real-time (single-pass) reconstruction pipeline.

The GUI's four scenario steps -- Solve by Frame, Fix Flip, Rigid Refit, Filter
All -- each sweep the whole scenario once (four passes). This module runs the
same four steps as ONE causal forward loop, a live tracker: frame i is solved,
flip-fixed, rigid-refit and filtered using only frames <= i, carrying the
history (the rigid-size window and the trajectory-filter state) forward.

It reuses the per-frame primitives of the batch steps unchanged --
``main.solve_document``, ``flip_fix.fix_frame``, ``rigid_refit.refit_frame`` with
a causal geometry -- and streams the trajectory filter with the SAME math as
``trajectory_filter`` (its ``_ca_block`` / ``_kf_update`` and the inner
window/median/hold computations), so the single pass matches the four passes
frame for frame (see unitests/test_online_pipeline.py).

The one ordering subtlety: the batch Rigid Refit estimates the causal geometry
from the SOLVER's own per-frame points (``flip_fix.solved_points`` /
``solved_rejection``) over the whole list before it refits any frame. Online,
earlier frames are already refit (their Computed overwritten), so the tracker
snapshots each frame's solver geometry right after the solve -- before Fix Flip
/ Rigid Refit touch it -- and feeds the running window from those snapshots,
reproducing ``rigid_refit.causal_geometry``'s inputs exactly.
"""
import bisect

import numpy as np
from scipy.spatial.transform import Rotation

import aircraft_io as aio
import main as algo
import flip_fix as ff
import reconstruction_utils as ru
import rigid_refit as rr
import temporal_outliers as to
import trajectory_filter as tf

# Reused, unchanged, from the batch filter (single source of truth for the math).
from trajectory_filter import (
    _ca_block, _kf_update, _position_cov, _measured_stats, _usable_flags,
    _tracks_wing_center, _ref_offset, keypoints_from_rotation,
    GEOM_CHANNELS, _GEOM_USABLE, filter_params, _parse_channels,
)


# --------------------------------------------------------------------------- #
# Streaming estimators (one frame at a time). Each ``advance`` is called on
# EVERY frame; ``meas`` is None on a gap (or an excluded channel), when a Kalman
# still predicts and the window/median/hold estimators simply re-evaluate.
# --------------------------------------------------------------------------- #
class _CAStepper:
    """Streaming m-axis constant-acceleration Kalman -- the loop body of
    ``trajectory_filter._ca_kalman`` as an object (shared ``_ca_block`` /
    ``_kf_update``). State [position, rate, accel] per axis."""

    def __init__(self, m, q, p0):
        self.m, self.q, self.p0 = m, q, p0
        self.x = self.P = None
        self.cache = {}

    def init(self, z, R):
        m = self.m
        self.x = np.zeros(3 * m)
        self.x[:m] = z
        self.P = np.zeros((3 * m, 3 * m))
        self.P[:m, :m] = R
        self.P[m:, m:] = self.p0 * np.eye(2 * m)

    def predict(self, dt):
        F, Q = _ca_block(dt, self.q, self.m, self.cache)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, R):
        self.x, self.P = _kf_update(self.x, self.P, z, R, self.m)

    @property
    def value(self):
        return None if self.x is None else self.x[:self.m].copy()


class _VecKF:
    """Vector (m) or scalar (m=1) CA Kalman. ``advance(t, dt, z, R)``: z the
    measurement (None = no update this frame), R its m x m covariance."""

    def __init__(self, m, q, p0):
        self.m = m
        self.st = _CAStepper(m, q, p0)
        self.started = False

    def advance(self, t_i, dt, z, R):
        if not self.started:
            if z is not None:
                self.st.init(np.atleast_1d(z).astype(float),
                             np.atleast_2d(R).astype(float))
                self.started = True
        else:
            self.st.predict(dt)
            if z is not None:
                self.st.update(np.atleast_1d(z).astype(float),
                               np.atleast_2d(R).astype(float))
        v = self.st.value
        if v is None:
            return None
        return float(v[0]) if self.m == 1 else v


class _PolyBuf:
    """Trailing-window polynomial, the inner computation of
    ``trajectory_filter._poly_fill`` (weights 1/std). ``m``=1 scalar or vector."""

    def __init__(self, window, degree, m):
        self.window, self.degree, self.m = window, degree, m
        self.tm, self.vals, self.w = [], [], []

    def advance(self, t_i, dt, val, scale):
        if val is not None:
            self.tm.append(t_i)
            self.vals.append(np.atleast_1d(val).astype(float))
            self.w.append(1.0 / float(scale))
        if not self.tm:
            return None
        k = len(self.tm)
        lo = max(0, k - self.window)
        xs = np.asarray(self.tm[lo:]) - t_i
        vs = np.asarray(self.vals[lo:])
        ws = np.asarray(self.w[lo:])
        deg = min(self.degree, len(xs) - 1)
        c = np.polyfit(xs, vs, deg, w=ws)[-1]
        return float(c[0]) if self.m == 1 else c


class _HoldBuf:
    """Causal hold of the last measurement (``_interp_fill``). Vector/scalar."""

    def __init__(self, m):
        self.m = m
        self.last = None

    def advance(self, t_i, dt, val, scale=None):
        if val is not None:
            self.last = np.atleast_1d(val).astype(float)
        if self.last is None:
            return None
        return float(self.last[0]) if self.m == 1 else self.last.copy()


class _MedianBuf:
    """Causal expanding median (``_expanding_median``). Scalar."""

    def __init__(self):
        self.vals = []

    def advance(self, t_i, dt, val, scale=None):
        if val is not None:
            self.vals.append(float(val))
        return float(np.median(self.vals)) if self.vals else None


class _SO3KF:
    """Streaming SO(3) CA Kalman -- the loop body of
    ``trajectory_filter._so3_kalman``. ``advance(t, dt, R, r)``: R a Rotation
    (None = no update), r the isotropic attitude variance [rad^2]."""

    def __init__(self, q, p0):
        self.q, self.p0 = q, p0
        self.Rn = None
        self.w = np.zeros(3)
        self.wd = np.zeros(3)
        self.P = None
        self.cache = {}

    def advance(self, t_i, dt, R, r):
        if self.Rn is None:
            if R is not None:
                self.Rn = R
                self.P = np.zeros((9, 9))
                self.P[:3, :3] = r * np.eye(3)
                self.P[3:, 3:] = self.p0 * np.eye(6)
            return self.Rn
        F, Q = _ca_block(dt, self.q, 3, self.cache)
        phi = self.w * dt + 0.5 * self.wd * dt * dt
        self.Rn = self.Rn * Rotation.from_rotvec(phi)
        self.w = self.w + self.wd * dt
        F = F.copy()
        F[:3, :3] = Rotation.from_rotvec(-phi).as_matrix()
        self.P = F @ self.P @ F.T + Q
        if R is not None:
            y = (self.Rn.inv() * R).as_rotvec()
            dx, self.P = _kf_update(np.zeros(9), self.P, y, r * np.eye(3), 3)
            self.Rn = self.Rn * Rotation.from_rotvec(dx[:3])
            self.w = self.w + dx[3:6]
            self.wd = self.wd + dx[6:9]
        return self.Rn


class _SO3PolyBuf:
    """Trailing-window SO(3) polynomial (``trajectory_filter._so3_poly``)."""

    def __init__(self, window, degree):
        self.window, self.degree = window, degree
        self.tm, self.rots, self.w = [], [], []

    def advance(self, t_i, dt, R, scale):
        if R is not None:
            self.tm.append(t_i)
            self.rots.append(R)
            self.w.append(1.0 / float(scale))
        if not self.tm:
            return None
        k = len(self.tm)
        lo = max(0, k - self.window)
        ref = self.rots[k - 1]
        rv = np.array([(ref.inv() * self.rots[j]).as_rotvec()
                       for j in range(lo, k)])
        xs = np.asarray(self.tm[lo:]) - t_i
        ws = np.asarray(self.w[lo:])
        deg = min(self.degree, len(xs) - 1)
        c = np.polyfit(xs, rv, deg, w=ws)[-1]
        return ref * Rotation.from_rotvec(c)


class _SO3Hold:
    """Causal hold of the last measured rotation (``_so3_fill``)."""

    def __init__(self):
        self.last = None

    def advance(self, t_i, dt, R, scale=None):
        if R is not None:
            self.last = R
        return self.last


class _Unwrapper:
    """Incremental angle unwrap matching ``np.unwrap`` over the measured
    sequence (discontinuity pi)."""

    def __init__(self):
        self.prev_raw = None
        self.prev_un = None

    def push(self, raw):
        if self.prev_raw is None:
            self.prev_un = raw
        else:
            d = raw - self.prev_raw
            d = (d + np.pi) % (2 * np.pi) - np.pi
            self.prev_un = self.prev_un + d
        self.prev_raw = raw
        return self.prev_un


# --------------------------------------------------------------------------- #
# Running rigid geometry (streaming ``rigid_refit.causal_geometry``)
# --------------------------------------------------------------------------- #
class _RunningGeometry:
    """Frame i's causal {L1, L2, alpha} from the solver's per-frame points, a
    streaming form of ``rigid_refit.causal_geometry`` (same sliding-window
    median over the last ``history_frames`` frames, usable values preferred)."""

    def __init__(self, history_frames=0, min_usable=10):
        self.N = int(history_frames or 0)
        if self.N < 0:
            raise ValueError("history_frames must be >= 0")
        self.k_min = max(1, int(min_usable))
        if self.N:
            self.k_min = min(self.k_min, self.N)
        self.win = {k: ([], []) for k in rr.GEOM_KEYS}      # sorted usable, all
        self.held = {k: [None, None] for k in rr.GEOM_KEYS}  # last usable, all
        self.contribs = []                                   # per-frame (good, every)

    def _add(self, contrib, sign):
        good, every = contrib
        for j, src in enumerate((good, every)):
            for k, v in (src or {}).items():
                lst = self.win[k][j]
                if sign > 0:
                    bisect.insort(lst, v)
                else:
                    del lst[bisect.bisect_left(lst, v)]

    def push(self, points, usable, accepted):
        """Add frame i's solver snapshot and return its {L1, L2, alpha} or None.

        ``points`` the solver's (4, 3) keypoints (``flip_fix.solved_points``),
        ``usable`` its per-size usable flags, ``accepted`` the solver's verdict
        (only accepted frames with a body rotation count, as in ``chain_indices``).
        """
        contrib = (None, None)
        if accepted and points is not None and ff.body_rotation(points) is not None:
            vals = dict(zip(rr.GEOM_KEYS, ff._shape(points)))
            good = {k: v for k, v in vals.items() if (usable or {}).get(k, True)}
            contrib = (good, vals)
        i = len(self.contribs)
        self.contribs.append(contrib)
        self._add(contrib, +1)
        if self.N > 0 and i - self.N >= 0:
            self._add(self.contribs[i - self.N], -1)
        g = {}
        for k in rr.GEOM_KEYS:
            if len(self.win[k][0]) >= self.k_min:
                self.held[k][0] = rr._median_sorted(self.win[k][0])
            if self.win[k][1]:
                self.held[k][1] = rr._median_sorted(self.win[k][1])
            g[k] = self.held[k][0] if self.held[k][0] is not None \
                else self.held[k][1]
        if any(v is None for v in g.values()):
            return None
        return {k: float(v) for k, v in g.items()}


# --------------------------------------------------------------------------- #
# Streaming trajectory filter (matches ``trajectory_filter.filter_scenario``)
# --------------------------------------------------------------------------- #
class OnlineFilter:
    """One-frame-at-a-time trajectory filter. ``step(meas, t_i, dt)`` returns
    the frame's ``Filtered`` block (or None during the causal warm-up / an
    unfilled gap), reproducing ``filter_scenario`` for every parameter set."""

    def __init__(self, params, track_wing):
        self.p = params
        self.track_wing = track_wing
        self.channels = set(_parse_channels(self.p["channels"]))
        self.sel_pos = [c for c in ("x", "y", "z") if c in self.channels]
        self.sel_ang = [c for c in ("yaw", "pitch", "roll") if c in self.channels]
        self.started = False       # a measurement has been seen
        self._build()

    # -- estimator construction -------------------------------------------- #
    def _scalar(self, q):
        if self.p["method"] == "kalman":
            return _VecKF(1, q, self.p["init_cov"])
        return _PolyBuf(self.p["window_size"], self.p["poly_degree"], 1)

    def _build(self):
        p = self.p
        # position
        if len(self.sel_pos) == 3:
            if p["method"] == "kalman":
                self.pos = _VecKF(3, p["process_noise_pos"], p["init_cov"])
            else:
                self.pos = _PolyBuf(p["window_size"], p["poly_degree"], 3)
            self.pos_axis = None
        else:
            self.pos = _HoldBuf(3)                 # base (holds full xyz)
            self.pos_axis = {c: self._scalar(p["process_noise_pos"])
                             for c in self.sel_pos}
        # rotation
        if not self.sel_ang:
            self.rot = _SO3Hold()
            self.rot_mode = "hold"
        elif p["orientation_model"] == "so3" and len(self.sel_ang) == 3:
            self.rot = (_SO3KF(p["process_noise_ang"], p["init_cov"])
                        if p["method"] == "kalman"
                        else _SO3PolyBuf(p["window_size"], p["poly_degree"]))
            self.rot_mode = "so3"
        else:
            self.rot = _HoldBuf(3)                 # base (holds full ypr)
            self.ang_est = {c: self._scalar(p["process_noise_ang"])
                            for c in self.sel_ang}
            self.unwrap = {c: _Unwrapper() for c in ("yaw", "pitch", "roll")}
            self.rot_mode = "euler"
        # geometry: a primary estimator per channel, plus an all-measured
        # fallback for the causal warm-up (see filter_scenario geometry block).
        self.geom, self.geom_fb = {}, {}
        for g in GEOM_CHANNELS:
            self.geom[g], self.geom_fb[g] = self._geom_estimators()

    def _geom_estimators(self):
        p = self.p
        mode = p["geometry_mode"]
        if mode == "filter":
            prim = self._scalar(p["process_noise_geom"])
            fb = (self._scalar(p["process_noise_geom"])
                  if p["unusable_policy"] == "exclude" else None)
        else:
            make = _MedianBuf if mode == "constant" else (lambda: _HoldBuf(1))
            prim = make()
            fb = make() if p["unusable_policy"] != "ignore" else None
        return prim, fb

    # -- per-channel gating (mirrors filter_scenario._frames) -------------- #
    def _gate(self, usable):
        """(feed?, std-scale) for a measured frame under the unusable policy."""
        policy = self.p["unusable_policy"]
        if policy == "exclude":
            return usable, 1.0
        if policy == "ignore":
            return True, 1.0
        return True, 1.0 if usable else self.p["unusable_noise_scale"]

    # -- one frame ---------------------------------------------------------- #
    def step(self, meas, t_i, dt, camera, M=None):
        p = self.p
        if meas is None and not self.started:
            return None                             # nothing measured yet
        if meas is not None:
            self.started = True
        center = self._step_position(meas, t_i, dt)
        R = self._step_rotation(meas, t_i, dt)
        gvals = self._step_geometry(meas, t_i, dt)

        if meas is None and not p["fill_rejected"]:
            return None
        if center is None or R is None or any(v is None for v in gvals):
            return None                             # causal warm-up
        center = np.asarray(center, dtype=float)
        if not (np.all(np.isfinite(center)) and np.all(np.isfinite(gvals))):
            return None
        Rm = R.as_matrix()
        if M is not None:                           # stabilized frame -> camera
            Rm = M.T @ Rm
            center = M.T @ center
        body_len, wing_span, cross = gvals
        c = center - _ref_offset(body_len, cross, Rm) if self.track_wing else center
        P = keypoints_from_rotation(c, Rm, body_len, wing_span, cross)

        coords_3d = {name: [float(v) for v in Pk]
                     for name, Pk in zip(aio.KEYPOINTS_3D, P)}
        coords_2d = {name: None for name in aio.KEYPOINTS_2D}
        if p["reproject_update_results"]:
            fx, fy, cx, cy = aio.camera_intrinsics(camera)
            for n3, n2, Pk in zip(aio.KEYPOINTS_3D, aio.KEYPOINTS_2D, P):
                if Pk[2] > 1e-9:
                    px = aio.project_pixel(Pk, fx, fy, cx, cy)
                    coords_2d[n2] = [float(px[0]), float(px[1])]
        return {
            "source": "measured" if meas is not None else "predicted",
            "xyz": [float(v) for v in c],
            "ypr_deg": [float(a) for a in np.rad2deg(ru.ypr_from_rotation(Rm))],
            "coords_3d": coords_3d,
            "coords_2d": coords_2d,
        }

    def _step_position(self, meas, t_i, dt):
        p = self.p
        if meas is not None:
            feed, scale = self._gate(meas["usable"]["position"])
            z = meas["xyz"] if feed else None
            cov = meas["cov"] * scale ** 2 if feed else None
        else:
            z = cov = None
        if self.pos_axis is None:
            if p["method"] == "kalman":
                return self.pos.advance(t_i, dt, z, cov)
            sc = scale if (meas is not None and z is not None) else 1.0
            return self.pos.advance(t_i, dt, z, sc)
        # partial: hold base + per-axis scalar override
        base = self.pos.advance(t_i, dt, z, None)
        out = None if base is None else np.asarray(base, dtype=float).copy()
        for j, c in enumerate(("x", "y", "z")):
            if c not in self.pos_axis:
                continue
            est = self.pos_axis[c]
            if p["method"] == "kalman":
                zj = None if z is None else z[j]
                rj = None if cov is None else np.array([[cov[j, j]]])
                v = est.advance(t_i, dt, zj, rj)
            else:
                zj = None if z is None else z[j]
                v = est.advance(t_i, dt, zj,
                                scale if (meas is not None and z is not None) else 1.0)
            if out is None:
                out = np.full(3, np.nan)
            out[j] = np.nan if v is None else v
        return out

    def _step_rotation(self, meas, t_i, dt):
        p = self.p
        base_r = np.deg2rad(p["meas_noise_ang_deg"]) ** 2
        if meas is not None:
            feed, scale = self._gate(meas["usable"]["rotation"])
            R = meas["R"] if feed else None
        else:
            R, scale = None, 1.0
        if self.rot_mode == "hold":
            return self.rot.advance(t_i, dt, R)
        if self.rot_mode == "so3":
            if p["method"] == "kalman":
                return self.rot.advance(t_i, dt, R, base_r * scale ** 2)
            return self.rot.advance(t_i, dt, R, scale)
        # euler
        if R is not None:
            raw = np.array(ru.ypr_from_rotation(R.as_matrix()))
            ang = np.array([self.unwrap[c].push(raw[j]) for j, c in
                            enumerate(("yaw", "pitch", "roll"))]) \
                if p["angle_unwrap"] else raw
        else:
            ang = None
        base = self.rot.advance(t_i, dt, ang, None)
        out = None if base is None else np.asarray(base, dtype=float).copy()
        for j, c in enumerate(("yaw", "pitch", "roll")):
            if c not in self.sel_ang:
                continue
            est = self.ang_est[c]
            aj = None if ang is None else ang[j]
            if p["method"] == "kalman":
                rj = None if aj is None else np.array([[base_r * scale ** 2]])
                v = est.advance(t_i, dt, aj, rj)
            else:
                v = est.advance(t_i, dt, aj, scale if aj is not None else 1.0)
            if out is None:
                out = np.full(3, np.nan)
            out[j] = np.nan if v is None else v
        if out is None or not np.all(np.isfinite(out)):
            return None
        return Rotation.from_matrix(ru.rotation_from_ypr(*out))

    def _step_geometry(self, meas, t_i, dt):
        p = self.p
        mode = p["geometry_mode"]
        policy = p["unusable_policy"]
        out = []
        for g in GEOM_CHANNELS:
            key = _GEOM_USABLE[g]
            if meas is not None:
                usable = meas["usable"][key]
                val = meas["geom"][g]
            else:
                usable = False
                val = None
            prim, fb = self.geom[g], self.geom_fb[g]
            if mode == "filter":
                # primary: exclude -> usable only; else all measured (downweight scaled)
                if policy == "exclude":
                    feed = usable
                    scale = 1.0
                elif policy == "ignore":
                    feed = val is not None
                    scale = 1.0
                else:                               # downweight
                    feed = val is not None
                    scale = 1.0 if usable else p["unusable_noise_scale"]
                pv = self._feed_geom_filter(prim, t_i, dt,
                                            val if feed else None, scale)
                fv = None
                if fb is not None:                  # exclude fallback: all measured
                    fv = self._feed_geom_filter(fb, t_i, dt, val, 1.0)
            else:
                # constant / per_frame: primary usable-only (all if ignore)
                pfeed = (val is not None) if policy == "ignore" else usable
                pv = prim.advance(t_i, dt, val if pfeed else None)
                fv = fb.advance(t_i, dt, val) if fb is not None else None
            out.append(pv if pv is not None else fv)
        return out

    def _feed_geom_filter(self, est, t_i, dt, val, scale):
        """Feed a geometry filter-mode scalar estimator: the Kalman takes a
        variance (meas_noise_geom**2 scaled), the polynomial a weight scale."""
        if self.p["method"] == "kalman":
            z = None if val is None else float(val)
            R = (None if val is None
                 else np.array([[self.p["meas_noise_geom"] ** 2 * scale ** 2]]))
            return est.advance(t_i, dt, z, R)
        return est.advance(t_i, dt, None if val is None else float(val),
                           scale if val is not None else 1.0)


# --------------------------------------------------------------------------- #
# The tracker: solve -> fix flip -> rigid refit -> filter, one frame at a time
# --------------------------------------------------------------------------- #
class OnlineTracker:
    """A live tracker over a scenario. ``push(doc)`` runs the four steps on one
    frame in order, using only frames <= i, and writes the frame's Computed
    (solve + flip + refit) and Filtered blocks. ``run(docs)`` pushes every frame
    and returns the aggregate counts for the status line."""

    def __init__(self, algo_params=None, weight_params=None, filter_overrides=None):
        self.ap = algo_params
        self.wp = weight_params
        self.fp = filter_params(override=filter_overrides)
        # Filter in a gimbal-stabilized world frame (undo a re-pointing camera),
        # matching the batch Filter All. Per frame, None when off or no pose.
        self.stabilize = bool((algo_params or {}).get("use_stabilizer_filter"))
        # Causal 2D temporal outlier detector (drops a keypoint that jumps for one
        # frame; see temporal_outliers). Off unless enabled in the algo params.
        ap = algo_params or {}
        self.detect_temporal_outliers = bool(ap.get("temporal_outliers", False))
        self.outlier_detector = (
            to.CausalKeypoint2DOutlierDetector(
                sigma_px=float(ap.get("sigma_px", 1.0)),
                threshold_sigma=float(ap.get("temporal_outlier_sigma", 6.0)),
                n_keypoints=len(aio.KEYPOINTS_2D))
            if self.detect_temporal_outliers else None)
        self.flip_params = dict(ff.FLIP_PARAMS)
        self.geom = _RunningGeometry(self.fp["refit_history_frames"],
                                     rr.REFIT_PARAMS["min_usable"])
        self.track_wing = None
        self.filt = None
        self.i = 0
        self.t_prev = 0.0
        self.anchor = None            # (time, stamp) of the first stamped frame
        self.last_geometry = None     # most recent causal {L1, L2, alpha}
        self.counts = dict(solved=0, failed=0, switched=0, refit=0,
                           filtered=0, predicted=0)

    def _time(self, doc):
        """Frame i's time [s], the causal recurrence of
        ``trajectory_filter.frame_times``."""
        p = self.fp
        s = doc.get("Time_stamp") if p["use_timestamps"] else None
        try:
            s = float(s) if s is not None else None
        except (TypeError, ValueError):
            s = None
        if s is not None and not np.isfinite(s):
            s = None
        step = 0.0 if self.i == 0 else self.t_prev + p["dt_seconds"]
        if s is None:
            return step
        if self.anchor is None:
            self.anchor = (step, s)
            return step
        t = self.anchor[0] + (s - self.anchor[1])
        return t if t > self.t_prev else step

    def _stab_rotation(self, doc):
        """Frame camera->world rotation from its Gimbal_pose, or None (off / no
        pose) -- the online analogue of ``stabilize_rotations_from_docs``."""
        if not self.stabilize:
            return None
        gp = doc.get("Gimbal_pose")
        if gp is None:
            return None
        return ru.stabilizer_rotation(gp.get("azimute", 0.0),
                                      gp.get("altitude", 0.0),
                                      gp.get("roll", 0.0))

    def _measurement(self, doc, M=None):
        """The filter's per-frame measurement (solver frame), or None for a
        gap -- mirrors ``filter_scenario``'s extraction. ``M`` (if given) rotates
        the tracked point and pose into the stabilized frame; _position_cov on
        the stabilized xyz is exactly the rotated LOS covariance."""
        st = _measured_stats(doc)
        if st is None:
            return None
        R = np.asarray(st["R"], dtype=float)
        body_len = st["body_len"]
        wing_span = st.get("wing_span", 0.0)
        cross = st.get("cross", 0.5)
        xyz = np.asarray(st["xyz"], dtype=float) + \
            (_ref_offset(body_len, cross, R) if self.track_wing else 0.0)
        if M is not None:
            xyz = M @ xyz
            R = M @ R
        return {"xyz": xyz, "cov": _position_cov(xyz, doc, self.fp),
                "R": Rotation.from_matrix(R),
                "geom": {"body_len": body_len, "wing_span": wing_span,
                         "cross": cross},
                "usable": _usable_flags(doc)}

    def push(self, doc):
        """Run solve -> fix flip -> rigid refit -> filter on one frame."""
        c = self.counts
        if self.track_wing is None:         # fixed for the run, from the 1st frame
            self.track_wing = _tracks_wing_center([doc])
            self.filt = OnlineFilter(self.fp, self.track_wing)

        # 0. temporal outlier detection (causal): flag gross 2D keypoint jumps so
        # the solve drops them (see solve_document / temporal_outliers). Always
        # write the field so this run is authoritative: when detection is off we
        # clear it to [], otherwise a stale flag from an earlier run on the same
        # in-memory docs would keep dropping keypoints and make the two runs
        # (detection on vs off) identical.
        if self.outlier_detector is not None:
            source = "Noisy_GT" if (self.ap or {}).get("input_noisy", True) else "GT"
            mask = self.outlier_detector.update(self.i, to._kp_px(doc, source))
            doc["Temporal_outliers_2D"] = [aio.KEYPOINTS_2D[j]
                                           for j in range(len(mask)) if mask[j]]
        else:
            doc["Temporal_outliers_2D"] = []

        # 1. solve this frame
        try:
            algo.solve_document(doc, params=self.ap, weights=self.wp)
            c["solved"] += 1
        except Exception:                   # a bad frame must not abort the run
            c["failed"] += 1

        # 2. snapshot the SOLVER's geometry now (before flip/refit touch Computed)
        P_solver = ff._points(doc)
        rej = doc.get("Rejection") or {}
        usable = {k: (rej.get("usable") or {}).get(k, True) for k in rr.GEOM_KEYS}
        geom_i = self.geom.push(P_solver, usable, not rej.get("reject"))
        if geom_i is not None:
            self.last_geometry = geom_i

        # 3. fix flip (strictly per frame)
        ff.fix_frame(doc, params=self.flip_params)
        if (doc.get("Flip_fix") or {}).get("switched"):
            c["switched"] += 1

        # 4. rigid refit with the causal geometry (skip before a size exists)
        if geom_i is not None:
            P = ff._points(doc)
            if P is not None and ff.body_rotation(P) is not None:
                if rr.refit_frame(doc, geom_i, rr.REFIT_PARAMS["unreject"]):
                    c["refit"] += 1

        # 5. filter this frame (optionally in a gimbal-stabilized world frame)
        t_i = self._time(doc)
        dt = 0.0 if self.i == 0 else t_i - self.t_prev
        M = self._stab_rotation(doc)
        block = self.filt.step(self._measurement(doc, M), t_i, dt,
                               doc["Camera_parameters"], M)
        doc["Filtered"] = block
        if block is not None:
            c["filtered" if block["source"] == "measured" else "predicted"] += 1
        self.t_prev = t_i
        self.i += 1
        return block

    def run(self, docs, progress=None):
        for k, d in enumerate(docs):
            self.push(d)
            if progress is not None:
                progress(k + 1, len(docs))
        return dict(self.counts)


def run_online(docs, algo_params=None, weight_params=None,
               filter_overrides=None, progress=None):
    """Run the single-pass real-time pipeline over ``docs`` (mutated in place).
    Returns the aggregate counts (solved / failed / switched / refit /
    filtered / predicted)."""
    return OnlineTracker(algo_params, weight_params, filter_overrides).run(
        docs, progress)
