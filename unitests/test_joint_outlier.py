"""Outlier handling in joint_solver.solve_joint (outlier_mode: off/flag/robust/drop).

A single keypoint off by many sigma can be DETECTED but not reliably LOCALISED
from one frame (the cross model has only 2 DOF of redundancy). These tests pin the
behaviour of each mode on a synthetic frame with one gross-outlier keypoint; they do
NOT assert that 'drop' always identifies the culprit (it cannot in general).
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

import main  # noqa: F401  (puts docs/ on sys.path for joint_solver)
from joint_solver import solve_joint, _local_points, OUTLIER_MODES

F, CX, CY = 110000.0, 960.0, 540.0
D = 3000.0
L1, L2, ALPHA = 15.0, 10.0, 0.5


def _frame(euler=(20, 35, 15), bearing=(0.15, 0.1, 1.0)):
    """A clean synthetic frame: pixel keypoints + body-axis velocity."""
    R = Rot.from_euler("xyz", euler, degrees=True).as_matrix()
    b = np.asarray(bearing, float)
    t = D * b / np.linalg.norm(b)
    P = _local_points(L1, L2, ALPHA) @ R.T + t
    proj = P[:, :2] / P[:, 2:3]
    kp = np.c_[proj[:, 0] * F + CX, proj[:, 1] * F + CY]
    return kp, R[:, 1]


def _solve(kp, V, **kw):
    return solve_joint(kp, V, D, f=F, cx=CX, cy=CY, sigma_px=0.5, **kw)


# ── mode plumbing ──────────────────────────────────────────────────────────────

def test_modes_constant():
    assert OUTLIER_MODES == ("off", "flag", "robust", "drop")


def test_bad_mode_raises():
    kp, V = _frame()
    with pytest.raises(ValueError):
        _solve(kp, V, outlier_mode="nope")


# ── clean frame: no mode ever alters it ─────────────────────────────────────────

@pytest.mark.parametrize("mode", OUTLIER_MODES)
def test_clean_frame_untouched(mode):
    kp, V = _frame()
    res = _solve(kp, V, outlier_mode=mode)
    assert res["reject"] is False
    assert res["outlier_idx"] is None
    assert "OUTLIER_SUSPECTED" not in res["reasons"]
    assert "KEYPOINT_OUTLIER" not in res["reasons"]


def test_clean_frame_off_matches_flag():
    # 'flag'/'off' only differ once a frame is inconsistent, so a clean frame is
    # bit-for-bit identical (no regression vs the pre-feature behaviour).
    kp, V = _frame()
    a = _solve(kp, V, outlier_mode="off")
    b = _solve(kp, V, outlier_mode="flag")
    assert a["reasons"] == b["reasons"]
    assert a["L1"] == pytest.approx(b["L1"])
    assert np.allclose(a["reproj_resid"], b["reproj_resid"])


# ── gross outlier present ───────────────────────────────────────────────────────

def _nose_outlier():
    kp, V = _frame()
    kp = kp.copy()
    kp[1, 0] += 50.0           # nose off by 50 px (sigma_px = 0.5 -> 100 sigma)
    return kp, V


def test_off_rejects_and_reports_no_index():
    kp, V = _nose_outlier()
    res = _solve(kp, V, outlier_mode="off")
    assert res["reject"] is True
    assert "FIT_INCONSISTENT" in res["hard_reasons"]
    assert res["outlier_idx"] is None


def test_flag_reports_index_but_keeps_reject():
    kp, V = _nose_outlier()
    res = _solve(kp, V, outlier_mode="flag")
    assert res["reject"] is True                      # still hard-rejected
    assert "OUTLIER_SUSPECTED" in res["soft_reasons"]
    assert res["outlier_idx"] is not None
    # the per-point residual the flag keys on is exposed
    assert res["reproj_resid"].shape == (4,)


def test_drop_salvages_nose_outlier():
    # On this frame the suspect (largest residual) IS the nose, so the drop refit
    # recovers the aircraft and the frame is salvaged. (Identification is not
    # reliable in general; this is a specific, checkable case.)
    kp, V = _nose_outlier()
    res = _solve(kp, V, outlier_mode="drop")
    assert res["outlier_idx"] == 1
    assert res["reject"] is False
    assert "KEYPOINT_OUTLIER" in res["soft_reasons"]
    assert "NO_REDUNDANCY" in res["soft_reasons"]     # dof 0 after a drop
    assert res["dof"] == 0
    # sizes recovered close to truth from the three good points + velocity
    assert res["L1"] == pytest.approx(L1, abs=0.5)
    assert res["L2"] == pytest.approx(L2, abs=0.5)


def test_drop_beats_off_on_sizes():
    kp, V = _nose_outlier()
    off = _solve(kp, V, outlier_mode="off")
    drop = _solve(kp, V, outlier_mode="drop")
    assert abs(drop["L2"] - L2) < abs(off["L2"] - L2)


def test_drop_respects_outlier_sigma_threshold():
    # A huge threshold means nothing is ever dropped: drop degrades to a reject.
    kp, V = _nose_outlier()
    res = _solve(kp, V, outlier_mode="drop", outlier_sigma=1e6)
    assert res["reject"] is True
    assert "KEYPOINT_OUTLIER" not in res["reasons"]


def test_drop_removes_at_most_one_point():
    # Two bad points: only ONE drop is ever attempted, so dof never goes below 0.
    # With a second outlier still present the salvage may (wrongly) succeed -- that
    # is the documented hazard -- but it is always marked low-confidence (dof == 0,
    # NO_REDUNDANCY), never presented as a fully-determined fit.
    kp, V = _frame()
    kp = kp.copy()
    kp[1, 0] += 50.0
    kp[2, 1] += 50.0
    res = _solve(kp, V, outlier_mode="drop")
    assert res["dof"] >= 0                                 # never over-dropped
    if "KEYPOINT_OUTLIER" in res["reasons"]:
        assert res["dof"] == 0
        assert "NO_REDUNDANCY" in res["soft_reasons"]      # low-confidence marker


def test_detects_via_residual_when_chi2_disabled():
    # A robust loss keeps a gross outlier's residual large; detection must fire on
    # that residual even when the chi-square test can never trip (huber loss +
    # p_value ~ 0), i.e. not solely on FIT_INCONSISTENT.
    kp, V = _nose_outlier()
    res = _solve(kp, V, outlier_mode="flag", loss="huber", f_scale=5.0,
                 p_value=1e-300)
    assert "FIT_INCONSISTENT" not in res["reasons"]        # chi-square disabled
    assert res["outlier_idx"] == 1                          # caught by the residual
    assert "OUTLIER_SUSPECTED" in res["soft_reasons"]


def test_no_residual_trigger_on_clean_frame_under_robust_loss():
    kp, V = _frame()
    res = _solve(kp, V, outlier_mode="flag", loss="huber", f_scale=5.0,
                 p_value=1e-300)
    assert res["outlier_idx"] is None
