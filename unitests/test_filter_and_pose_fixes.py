"""Tests for the trajectory-filter / pose fixes: time axis, Kalman start,
SO(3) orientation filter, usable-flag policy, range-reference tracking, LOS
noise model and the corrected Euler convention of compute_6dof."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import aircraft_io as aio
import reconstruction_utils as ru
import trajectory_filter as tf

CAM = {"fov_X_deg": 0.5, "fov_Y_deg": 0.5, "H_pixels": 512, "W_pixels": 512}


def _doc(center, R, body_len=10.0, span=12.0, cross=0.45, reject=False,
         usable=None, time_stamp=None, range_reference=None):
    """A solved document whose Computed solution is the given rigid pose."""
    P = tf.keypoints_from_rotation(center, R, body_len, span, cross)
    doc = {"Camera_parameters": dict(CAM),
           "Coordinates_3D": {}, "Coordinates_2D": {}}
    for k in aio.KEYPOINTS_3D:
        doc["Coordinates_3D"][k] = aio.variant_block(aio.VARIANTS_3D)
    for k in aio.KEYPOINTS_2D:
        doc["Coordinates_2D"][k] = aio.variant_block()
    for k, Pk in zip(aio.KEYPOINTS_3D, P):
        doc["Coordinates_3D"][k]["Computed"] = aio.vec3(Pk)
    if reject:
        doc["Rejection"] = {"reject": True, "hard_reasons": ["TEST"]}
    elif usable is not None:
        doc["Rejection"] = {"reject": False, "usable": dict(usable)}
    if time_stamp is not None:
        doc["Time_stamp"] = time_stamp
    if range_reference is not None:
        doc["Range_reference"] = range_reference
    return doc


def _R(yaw=0.0, pitch=0.0, roll=0.0):
    return ru.rotation_from_ypr(*np.deg2rad([yaw, pitch, roll]))


def _filtered_rot(doc):
    P = np.array([doc["Filtered"]["coords_3d"][k] for k in aio.KEYPOINTS_3D])
    return ru.compute_6dof(*P)["R"]


def _rot_err_deg(R1, R2):
    return np.rad2deg(np.linalg.norm(Rotation.from_matrix(R1.T @ R2).as_rotvec()))


# --------------------------------------------------------------------------- #
# Euler convention / compute_6dof
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ypr", [(0, 0, 0), (30, 10, -20), (-150, 60, 170),
                                 (90, -45, 5)])
def test_ypr_rotation_roundtrip(ypr):
    a = np.deg2rad(ypr)
    R = ru.rotation_from_ypr(*a)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(ru.ypr_from_rotation(R), a, atol=1e-9)


def test_euler_semantics_pitch_raises_nose_roll_about_body():
    nose = _R(pitch=20)[:, 1]                       # body axis (tail->nose)
    assert np.isclose(np.rad2deg(np.arcsin(nose[2])), 20.0)
    R = _R(roll=30)
    assert np.allclose(R[:, 1], [0, 1, 0])          # roll keeps the body axis
    assert np.isclose(np.rad2deg(np.arctan2(-R[2, 0], R[2, 2])), 30.0)
    R = _R(yaw=40)
    assert np.isclose(R[2, 1], 0.0) and np.allclose(R[:, 2], [0, 0, 1])


def test_compute_6dof_wings_orthogonalised_body_kept():
    R = _R(25, -10, 15)
    P1, P2, P3, P4 = tf.keypoints_from_rotation([1, 2, 300], R, 10, 12, 0.4)
    P4 = P4 + 0.8 * R[:, 1]                         # swept, non-perpendicular wing
    pose = ru.compute_6dof(P1, P2, P3, P4)
    Rp = pose["R"]
    assert np.allclose(Rp.T @ Rp, np.eye(3), atol=1e-12)
    assert np.allclose(Rp[:, 1], R[:, 1], atol=1e-12)   # body axis exact
    assert np.allclose(ru.rotation_from_ypr(pose["yaw"], pose["pitch"],
                                            pose["roll"]), Rp, atol=1e-9)


# --------------------------------------------------------------------------- #
# time axis
# --------------------------------------------------------------------------- #
def _stamped(ts):
    return [{"Time_stamp": t} for t in ts]


def test_frame_times_uses_timestamps_offset_to_zero():
    t = tf.frame_times(_stamped([10.0, 10.1, 10.35]))
    assert np.allclose(t, [0.0, 0.1, 0.35])


@pytest.mark.parametrize("docs, expected", [
    (_stamped([0.0, 0.2, 0.1]), [0, 0.2, 0.7]),            # not increasing
    (_stamped([0.0, 0.1, 0.1]), [0, 0.1, 0.6]),            # repeated
    ([{"Time_stamp": 0.0}, {}, {"Time_stamp": 2.0}], [0, 0.5, 2.0]),  # missing one
    (_stamped([0.0, float("nan"), 0.2]), [0, 0.5, 1.0]),   # back on the clock: too early
    ([{}, {}, {}], [0, 0.5, 1.0]),                         # none: the dt grid
    ([{}, {"Time_stamp": 100.0}, {"Time_stamp": 100.2}], [0, 0.5, 0.7]),
])
def test_frame_times_steps_dt_over_bad_stamps(docs, expected):
    """A frame without a usable stamp (missing, NaN, not after the previous
    frame) is dt after the previous frame; stamps keep the first stamped
    frame's clock."""
    assert np.allclose(tf.frame_times(docs, {"dt_seconds": 0.5}), expected)


def test_frame_times_is_causal():
    """Frame i's time never depends on a later frame's stamp."""
    a = _stamped([0.0, 0.1, 0.25, 0.4, 0.5])
    ref = tf.frame_times(a)
    for bad in (float("nan"), None, -5.0, 1e9):
        b = _stamped([0.0, 0.1, 0.25, 0.4, 0.5])
        b[3]["Time_stamp"] = bad
        assert np.allclose(tf.frame_times(b)[:3], ref[:3])


def test_frame_times_use_timestamps_off():
    t = tf.frame_times(_stamped([0.0, 0.3, 0.4]),
                       {"use_timestamps": False, "dt_seconds": 2.0})
    assert np.allclose(t, [0, 2, 4])


def test_timestamps_track_nonuniform_sampling():
    """A constant-velocity track sampled at irregular times: with the stamps the
    filter follows it; a uniform grid mistakes the jumps for accelerations."""
    rng = np.random.default_rng(1)
    ts = np.cumsum(rng.choice([0.05, 0.1, 0.3], size=60))
    v = np.array([30.0, -10.0, 5.0])
    docs = [_doc(np.array([0, 0, 3000.0]) + v * t, _R(), time_stamp=float(t))
            for t in ts]
    truth = [np.array([0, 0, 3000.0]) + v * t for t in ts]

    def err(params):
        tf.filter_scenario(docs, params)
        return np.mean([np.linalg.norm(np.array(d["Filtered"]["xyz"]) - c)
                        for d, c in zip(docs[10:], truth[10:])])
    p = {"meas_noise_pos_m": 0.5, "dt_seconds": 0.1}
    assert err(p) < 0.05
    assert err(dict(p, use_timestamps=False)) > 5 * err(p)


# --------------------------------------------------------------------------- #
# Kalman start: no double-counted first measurement, nothing before it
# --------------------------------------------------------------------------- #
def test_kalman_first_measurement_counted_once():
    t = np.arange(3, dtype=float)
    out = tf._kalman_1d(t, np.array([0, 1]), np.array([0.0, 6.0]),
                        q=0.0, r=1.0, p0=1e-12)       # static, equal weights
    assert out[0] == pytest.approx(0.0)
    assert out[1] == pytest.approx(3.0, abs=1e-6)     # (0+6)/2, not (0+0+6)/3
    assert out[2] == pytest.approx(3.0, abs=1e-6)     # predict-only


def test_causal_warmup_has_no_filtered_block():
    docs = [_doc([0, 0, 300.0], _R(), reject=True) for _ in range(3)]
    docs += [_doc([0, 0, 300.0 + i], _R()) for i in range(5)]
    res = tf.filter_scenario(docs)
    assert res[:3] == [None, None, None]
    assert all(r is not None for r in res[3:])
    assert np.allclose(res[3]["xyz"], [0, 0, 300.0])  # starts AT the measurement


# --------------------------------------------------------------------------- #
# SO(3) orientation filter
# --------------------------------------------------------------------------- #
def _pitch_loop(n=80, gap=range(40, 46), noise_deg=0.0, seed=0):
    """A loop: pitch sweeps through +90 deg (Euler gimbal lock) at a constant
    rate about the wing axis, with a gap of rejected frames at the top."""
    rng = np.random.default_rng(seed)
    docs, truth = [], []
    for i in range(n):
        R = _R(yaw=30, pitch=-30 + 3.0 * i, roll=10)
        truth.append(R)
        Rm = R
        if noise_deg:
            Rm = Rotation.from_rotvec(np.deg2rad(noise_deg) * rng.normal(size=3)
                                      ).as_matrix() @ R
        docs.append(_doc([0, 0, 500.0 + i], Rm, reject=i in gap))
    return docs, truth


def test_so3_filter_tracks_through_gimbal_lock_and_gap():
    docs, truth = _pitch_loop()
    tf.filter_scenario(docs, {"process_noise_ang": 0.1})
    errs = [_rot_err_deg(_filtered_rot(d), R)
            for d, R in zip(docs[15:], truth[15:])]
    assert max(errs) < 0.5                           # incl. the 6-frame gap at pitch~90


def test_so3_filter_reduces_noise_where_euler_fails():
    docs, truth = _pitch_loop(gap=(), noise_deg=2.0)
    raw = [_rot_err_deg(tf._measured_stats(d)["R"], R)
           for d, R in zip(docs[20:], truth[20:])]
    p = {"meas_noise_ang_deg": 2.0, "process_noise_ang": 1e-8}

    def err(model):
        tf.filter_scenario(docs, dict(p, orientation_model=model))
        return np.mean([_rot_err_deg(_filtered_rot(d), R)
                        for d, R in zip(docs[20:], truth[20:])])
    e_so3 = err("so3")
    assert e_so3 < 0.6 * np.mean(raw)
    assert err("euler") > 3 * e_so3          # Euler angles break at the lock


def test_so3_poly_tracks_through_gimbal_lock():
    docs, truth = _pitch_loop(gap=())
    tf.filter_scenario(docs, {"method": "poly", "window_size": 7})
    errs = [_rot_err_deg(_filtered_rot(d), R) for d, R in zip(docs, truth)]
    assert max(errs) < 1e-6


# --------------------------------------------------------------------------- #
# Rejection.usable policy
# --------------------------------------------------------------------------- #
def _bad_rotation_scenario(n=40, first_usable=0):
    """Frames < first_usable flag rotation unusable; every third unusable frame
    after that also carries a 25 deg-off rotation."""
    docs, truth = [], []
    for i in range(n):
        R = _R(yaw=0.5 * i)
        truth.append(R)
        bad = i < first_usable or i % 3 == 0
        Rm = _R(yaw=0.5 * i + 25) if (bad and i >= first_usable) else R
        docs.append(_doc([0, 0, 500.0], Rm, usable={
            "position": True, "rotation": not bad,
            "L1": True, "L2": True, "alpha": True}))
    return docs, truth


def _mean_rot_err(docs, truth, start=5):
    return np.mean([_rot_err_deg(_filtered_rot(d), R)
                    for d, R in zip(docs[start:], truth[start:])
                    if d.get("Filtered")])


def test_unusable_exclude_and_downweight_beat_ignore():
    docs, truth = _bad_rotation_scenario()
    e = {}
    for pol in tf.UNUSABLE_POLICIES:
        tf.filter_scenario(docs, {"unusable_policy": pol})
        e[pol] = _mean_rot_err(docs, truth)
    assert e["exclude"] < e["downweight"] < e["ignore"]


def test_unusable_downweight_covers_warmup_exclude_does_not():
    docs, _ = _bad_rotation_scenario(first_usable=10)
    res = tf.filter_scenario(docs, {"unusable_policy": "exclude"})
    assert all(r is None for r in res[:10]) and res[10] is not None
    res = tf.filter_scenario(docs, {"unusable_policy": "downweight"})
    assert all(r is not None for r in res)


def test_geometry_warmup_then_usable_only():
    """Downweight: geometry uses all frames until the first L1-usable one, then
    only the usable frames (a robust constant)."""
    docs = []
    for i in range(20):
        ok = i >= 5
        docs.append(_doc([0, 0, 500.0], _R(), body_len=10.0 if ok else 14.0,
                         usable={"position": True, "rotation": True,
                                 "L1": ok, "L2": True, "alpha": True}))
    tf.filter_scenario(docs)

    def L1(d):
        c = d["Filtered"]["coords_3d"]
        return np.linalg.norm(np.subtract(c["P2_nose"], c["P1_tail"]))
    assert L1(docs[0]) == pytest.approx(14.0)
    assert all(L1(d) == pytest.approx(10.0) for d in docs[5:])


# --------------------------------------------------------------------------- #
# range-reference tracking
# --------------------------------------------------------------------------- #
def _nose_on_scenario(ref, n=40, seed=0):
    """Nose-on track (body axis along the line of sight): the per-frame L1 /
    cross are noisy (unobservable nose-on) but the wings' crossing -- the point
    a "wing_center" range measures -- is exact."""
    rng = np.random.default_rng(seed)
    R = np.column_stack(([1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]))  # nose -> +z
    docs, wing_mid = [], []
    for i in range(n):
        m = np.array([0.1 * i, 0.0, 3000.0 + 2.0 * i])
        wing_mid.append(m)
        L1 = 10.0 + rng.normal(0, 3.0)
        cross = float(np.clip(0.45 + rng.normal(0, 0.1), 0.05, 0.95))
        center = m - (cross - 0.5) * L1 * R[:, 1]
        docs.append(_doc(center, R, body_len=L1, cross=cross,
                         range_reference=ref, time_stamp=0.1 * i))
    return docs, wing_mid


def _wing_mid_err(docs, wing_mid):
    out = []
    for d, m in zip(docs[5:], wing_mid[5:]):
        c = d["Filtered"]["coords_3d"]
        out.append(np.linalg.norm(0.5 * (np.array(c["P3_left_wing"])
                                         + c["P4_right_wing"]) - m))
    return np.mean(out)


def test_tracks_range_reference_point():
    docs_w, mid = _nose_on_scenario("wing_center")
    docs_b, _ = _nose_on_scenario("body_center")
    p = {"meas_noise_pos_m": 0.5}
    tf.filter_scenario(docs_w, p)
    tf.filter_scenario(docs_b, p)
    e_w, e_b = _wing_mid_err(docs_w, mid), _wing_mid_err(docs_b, mid)
    assert e_w < 0.1
    assert e_b > 3 * e_w


def test_wing_center_noiseless_roundtrip():
    R = _R(20, 5, -10)
    docs = [_doc([2.0 * i, 0, 800.0], R, cross=0.3, time_stamp=0.1 * i,
                 range_reference="wing_center") for i in range(10)]
    tf.filter_scenario(docs, {"method": "poly"})   # exact on linear motion
    for d in docs:
        st = tf._measured_stats(d)
        assert np.allclose(d["Filtered"]["xyz"], st["xyz"], atol=1e-6)


def test_tracked_point_is_the_first_frames_range_reference():
    """Causal: the first frame's Range_reference picks the tracked point,
    whatever the later frames say."""
    docs, _ = _nose_on_scenario("body_center")
    assert not tf._tracks_wing_center(docs)
    docs[0]["Range_reference"] = "wing_center"
    assert tf._tracks_wing_center(docs)
    assert not tf._tracks_wing_center([])


@pytest.mark.parametrize("params", [
    {}, {"method": "poly"}, {"geometry_mode": "filter"},
    {"geometry_mode": "per_frame"}, {"unusable_policy": "exclude"},
    {"unusable_policy": "exclude", "geometry_mode": "filter"},
    {"orientation_model": "euler"}, {"position_noise_model": "los"}])
def test_filter_scenario_uses_no_future_frame(params):
    """Every frame's filtered output is unchanged when later frames change:
    their stamps, usable flags, range reference, rejection and measurements."""
    rng = np.random.default_rng(3)

    def scenario(change):
        docs = []
        for i in range(30):
            late = change and i >= 15
            usable = {"position": True, "rotation": i % 4 != 1,
                      "L1": i >= 6 or late, "L2": i % 5 != 2,
                      "alpha": not late}
            R = _R(yaw=2.0 * i + (40 * rng.random() if late else 0.0))
            docs.append(_doc([1.0 * i, 0.5 * i, 900.0], R,
                             body_len=10.0 + (5 if late else 0) + 0.1 * (i % 3),
                             reject=late and i % 2 == 0, usable=usable,
                             time_stamp=(0.1 * i if not late else 7.0 - i),
                             range_reference=("wing_center" if late
                                              else None)))
        return docs
    a, b = scenario(False), scenario(True)
    tf.filter_scenario(a, params)
    tf.filter_scenario(b, params)
    for da, db in zip(a[:15], b[:15]):
        assert (da["Filtered"] is None) == (db["Filtered"] is None)
        if da["Filtered"]:
            assert np.allclose(da["Filtered"]["xyz"], db["Filtered"]["xyz"])
            for k in aio.KEYPOINTS_3D:
                assert np.allclose(da["Filtered"]["coords_3d"][k],
                                   db["Filtered"]["coords_3d"][k])


def test_exclude_geometry_warmup_uses_frames_so_far():
    """Under "exclude" the geometry before the first usable frame is the
    estimate from all frames so far (it used to depend on whether a usable
    frame came later)."""
    docs = []
    for i in range(20):
        ok = i >= 5
        docs.append(_doc([0, 0, 500.0], _R(), body_len=10.0 if ok else 14.0,
                         usable={"position": True, "rotation": True,
                                 "L1": ok, "L2": True, "alpha": True}))
    tf.filter_scenario(docs, {"unusable_policy": "exclude"})

    def L1(d):
        c = d["Filtered"]["coords_3d"]
        return np.linalg.norm(np.subtract(c["P2_nose"], c["P1_tail"]))
    assert L1(docs[0]) == pytest.approx(14.0)
    assert all(L1(d) == pytest.approx(10.0) for d in docs[5:])


# --------------------------------------------------------------------------- #
# position noise model + weighted poly + params
# --------------------------------------------------------------------------- #
def test_los_position_covariance():
    xyz = np.array([300.0, -400.0, 1200.0])
    p = tf.filter_params({"position_noise_model": "los",
                          "meas_noise_pos_m": 5.0, "meas_noise_lateral_px": 2.0})
    C = tf._position_cov(xyz, {"Camera_parameters": CAM}, p)
    u = xyz / np.linalg.norm(xyz)
    fx, fy, _, _ = aio.camera_intrinsics(CAM)
    s_lat = 2.0 * np.linalg.norm(xyz) / (0.5 * (fx + fy))
    assert u @ C @ u == pytest.approx(25.0)
    e = np.cross(u, [0, 1.0, 0]); e /= np.linalg.norm(e)
    assert e @ C @ e == pytest.approx(s_lat ** 2)
    iso = tf._position_cov(xyz, {"Camera_parameters": CAM},
                           tf.filter_params({"meas_noise_pos_m": 5.0}))
    assert np.allclose(iso, 25.0 * np.eye(3))


def test_poly_fill_weights_suppress_downweighted_outlier():
    t = np.arange(6, dtype=float)
    vals = 2.0 * t
    vals[3] += 50.0
    s = np.ones(6); s[3] = 1e6
    out = tf._poly_fill(t, np.arange(6), vals, window=6, degree=1, scale=s)
    assert out[5] == pytest.approx(10.0, abs=1e-6)


@pytest.mark.parametrize("bad", [
    {"unusable_policy": "nope"},
    {"unusable_noise_scale": 0.5},
    {"orientation_model": "quat"},
    {"position_noise_model": "nope"},
    {"meas_noise_lateral_px": -1},
])
def test_new_filter_params_validated(bad):
    with pytest.raises(ValueError):
        tf.filter_params(bad)


# --------------------------------------------------------------------------- #
# scenario loader carries the trajectory time stamps
# --------------------------------------------------------------------------- #
def _write_scenario(folder, n=3, with_traj=True):
    import json
    kp = {"tail": [0, 0, 995.0], "nose": [0, 0, 1005.0],
          "left_wing": [-6, 0, 1000.0], "right_wing": [6, 0, 1000.0],
          "center": [0, 0, 1000.0]}
    # The measured 2D keypoints (camera_view) are the solver's real input.
    kp2d = {"tail": [256.0, 256.0], "nose": [256.0, 266.0],
            "left_wing": [250.0, 256.0], "right_wing": [262.0, 256.0],
            "center": [256.0, 256.0]}
    files = {
        "S_camera.json": {"H": 512, "W": 512, "FOV_H": 0.5, "FOV_V": 0.5},
        "S_camera_view.json": {"camera_view": [
            dict(kp2d, id=i) for i in range(n)]},
        "S_coords_wrt_camera.json": {"coords_wrt_camera": [
            dict(kp, id=i) for i in range(n)]},
    }
    if with_traj:   # listed out of order: matched by id
        files["S_trajectory.json"] = {"trajectory": [
            {"id": i, "time_stamp": 5.0 + 0.25 * i} for i in reversed(range(n))]}
    for name, obj in files.items():
        (folder / name).write_text(json.dumps(obj))


def test_load_scenario_reads_time_stamps(tmp_path):
    from viewer import load_scenario, scenario_doc
    _write_scenario(tmp_path)
    scn = load_scenario(str(tmp_path))
    assert scn["times"] == [5.0, 5.25, 5.5]
    docs = [scenario_doc(scn, i) for i in range(scn["n"])]
    assert [d["Time_stamp"] for d in docs] == [5.0, 5.25, 5.5]
    assert np.allclose(tf.frame_times(docs), [0.0, 0.25, 0.5])


def test_load_scenario_without_trajectory(tmp_path):
    from viewer import load_scenario, scenario_doc
    _write_scenario(tmp_path, with_traj=False)
    scn = load_scenario(str(tmp_path))
    assert scn["times"] is None
    assert "Time_stamp" not in scenario_doc(scn, 0)
