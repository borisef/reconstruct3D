"""Tests for reconstruction_utils.py — the three solvers and 6-DOF pose."""
import numpy as np
import pytest

import reconstruction_utils as ru
import aircraft_io as aio


# ── GT data fixture ────────────────────────────────────────────────────────────

def _gt():
    """Synthetic GT matching generate_input.build_ground_truth()."""
    center = np.array([20.0, -15.0, 2000.0])
    body_dir = ru._normalize([0.3, 0.1, 1.0])
    wing_dir = ru._normalize(np.cross([0.0, 1.0, 0.0], body_dir))
    P1 = center - body_dir * 15.0
    P2 = center + body_dir * 15.0
    P3 = center - wing_dir * 20.0
    P4 = center + wing_dir * 20.0
    V = body_dir
    D = float(np.linalg.norm(0.5 * (P1 + P2)))
    cam = {"W_pixels": 1920, "H_pixels": 1080, "fov_X_deg": 5.0,
           "fov_Y_deg": float(np.degrees(
               2.0 * np.arctan(np.tan(np.radians(5.0) / 2.0) * 1080 / 1920)))}
    fx, fy, cx, cy = aio.camera_intrinsics(cam)
    u1, v1 = aio.pixel_to_normalized(aio.project_pixel(P1, fx, fy, cx, cy),
                                      fx, fy, cx, cy)
    u2, v2 = aio.pixel_to_normalized(aio.project_pixel(P2, fx, fy, cx, cy),
                                      fx, fy, cx, cy)
    u3, v3 = aio.pixel_to_normalized(aio.project_pixel(P3, fx, fy, cx, cy),
                                      fx, fy, cx, cy)
    u4, v4 = aio.pixel_to_normalized(aio.project_pixel(P4, fx, fy, cx, cy),
                                      fx, fy, cx, cy)
    return dict(P1=P1, P2=P2, P3=P3, P4=P4, V=V, D=D,
                u1=u1, v1=v1, u2=u2, v2=v2,
                u3=u3, v3=v3, u4=u4, v4=v4)


# ── camera helpers ─────────────────────────────────────────────────────────────

def test_focal_length_from_fov_90deg():
    f = ru.focal_length_from_fov(100.0, np.pi / 2)
    assert f == pytest.approx(50.0)

def test_focal_length_from_fov_formula():
    W, fov = 200.0, np.radians(60.0)
    expected = W / (2.0 * np.tan(fov / 2.0))
    assert ru.focal_length_from_fov(W, fov) == pytest.approx(expected)

def test_normalize_coords_centre():
    n = ru.normalize_coords(50.0, 50.0, 50.0, 50.0, 100.0)
    assert np.allclose(n, [0.0, 0.0])

def test_normalize_coords_offset():
    n = ru.normalize_coords(60.0, 50.0, 50.0, 50.0, 100.0)
    assert np.isclose(n[0], 0.1)
    assert np.isclose(n[1], 0.0)

# ── body_solution1 ─────────────────────────────────────────────────────────────

def test_body_solution1_recovers_P1():
    g = _gt()
    P1_est, _ = ru.body_solution1(g["u1"], g["v1"], g["u2"], g["v2"],
                                   g["V"], g["D"])
    assert np.allclose(P1_est, g["P1"], atol=1e-5)

def test_body_solution1_recovers_P2():
    g = _gt()
    _, P2_est = ru.body_solution1(g["u1"], g["v1"], g["u2"], g["v2"],
                                   g["V"], g["D"])
    assert np.allclose(P2_est, g["P2"], atol=1e-5)

def test_body_solution1_midpoint_distance():
    g = _gt()
    P1_est, P2_est = ru.body_solution1(g["u1"], g["v1"], g["u2"], g["v2"],
                                        g["V"], g["D"])
    midpoint = 0.5 * (P1_est + P2_est)
    assert np.isclose(np.linalg.norm(midpoint), g["D"], atol=1e-5)

# ── body_solution2 ─────────────────────────────────────────────────────────────

def test_body_solution2_recovers_P1():
    g = _gt()
    P1_est, _ = ru.body_solution2(g["u1"], g["v1"], g["u2"], g["v2"],
                                   g["V"], g["D"])
    assert np.allclose(P1_est, g["P1"], atol=1e-4)

def test_body_solution2_recovers_P2():
    g = _gt()
    _, P2_est = ru.body_solution2(g["u1"], g["v1"], g["u2"], g["v2"],
                                   g["V"], g["D"])
    assert np.allclose(P2_est, g["P2"], atol=1e-4)

def test_body_solution2_midpoint_distance():
    g = _gt()
    P1_est, P2_est = ru.body_solution2(g["u1"], g["v1"], g["u2"], g["v2"],
                                        g["V"], g["D"])
    midpoint = 0.5 * (P1_est + P2_est)
    assert np.isclose(np.linalg.norm(midpoint), g["D"], atol=1e-4)

# ── wings_solution ─────────────────────────────────────────────────────────────

def test_wings_solution_recovers_P3():
    g = _gt()
    P3_est, _ = ru.wings_solution(g["u3"], g["v3"], g["u4"], g["v4"],
                                   g["V"], g["D"])
    assert np.allclose(P3_est, g["P3"], atol=1e-5)

def test_wings_solution_recovers_P4():
    g = _gt()
    _, P4_est = ru.wings_solution(g["u3"], g["v3"], g["u4"], g["v4"],
                                   g["V"], g["D"])
    assert np.allclose(P4_est, g["P4"], atol=1e-5)

def test_wings_solution_midpoint_distance():
    g = _gt()
    P3_est, P4_est = ru.wings_solution(g["u3"], g["v3"], g["u4"], g["v4"],
                                        g["V"], g["D"])
    midpoint = 0.5 * (P3_est + P4_est)
    assert np.isclose(np.linalg.norm(midpoint), g["D"], atol=1e-5)

# ── compute_6dof ───────────────────────────────────────────────────────────────

def test_compute_6dof_translation_is_body_centre():
    g = _gt()
    result = ru.compute_6dof(g["P1"], g["P2"], g["P3"], g["P4"])
    expected = 0.5 * (g["P1"] + g["P2"])
    assert np.allclose(result["translation"], expected, atol=1e-10)

def test_compute_6dof_R_orthonormal():
    g = _gt()
    R = ru.compute_6dof(g["P1"], g["P2"], g["P3"], g["P4"])["R"]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)

def test_compute_6dof_R_right_handed():
    g = _gt()
    R = ru.compute_6dof(g["P1"], g["P2"], g["P3"], g["P4"])["R"]
    assert np.isclose(np.linalg.det(R), 1.0)

def test_compute_6dof_Y_column_is_body_direction():
    g = _gt()
    R = ru.compute_6dof(g["P1"], g["P2"], g["P3"], g["P4"])["R"]
    expected = g["V"]  # body_dir == velocity unit vector
    assert np.allclose(np.abs(R[:, 1]), np.abs(expected), atol=1e-8)


# ── 2D-corrected velocity ──────────────────────────────────────────────────────

def _body_rays(c, b, L=10.0):
    P1, P2 = c - 0.5 * L * b, c + 0.5 * L * b
    return P1[:2] / P1[2], P2[:2] / P2[2]


def _angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(ru._normalize(a) @ ru._normalize(b), -1, 1)))


def test_correct_velocity_exact_off_axis():
    """Perspective-exact: a velocity along the true body is returned unchanged,
    also far off-axis (the old orthographic azimuth swap erred there)."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        b = ru._normalize(rng.normal(size=3))
        c = np.array([rng.uniform(-150, 150), rng.uniform(-150, 150), 3000.0])
        uv1, uv2 = _body_rays(c, b)
        out = ru.correct_velocity_with_2d(200 * b, uv1, uv2)
        assert _angle_deg(out, b) < 1e-4                  # old: up to ~1 deg


def test_correct_velocity_replaces_azimuth_keeps_tilt_and_magnitude():
    b = ru._normalize([1.0, 0.3, 0.8])
    c = np.array([20.0, -10.0, 3000.0])
    uv1, uv2 = _body_rays(c, b)
    m = ru._normalize(c)
    # rotate b about the line of sight: wrong azimuth, same depth tilt
    V = 150 * (ru.Rotation.from_rotvec(np.deg2rad(20) * m).as_matrix() @ b)
    out = ru.correct_velocity_with_2d(V, uv1, uv2)
    assert np.linalg.norm(out) == pytest.approx(150.0)
    assert _angle_deg(out, b) < 0.05                      # azimuth from 2D
    d1, d2 = np.r_[uv1, 1.0], np.r_[uv2, 1.0]
    mm = ru._normalize(ru._normalize(d1) + ru._normalize(d2))
    assert out @ mm == pytest.approx(V @ mm)              # depth tilt kept


def test_correct_velocity_uses_oriented_2d_direction():
    b = ru._normalize([1.0, 0.0, 0.5])
    c = np.array([0.0, 0.0, 3000.0])
    uv1, uv2 = _body_rays(c, b)
    V = 100 * ru._normalize([0.2, 1.0, 0.5])
    fwd = ru.correct_velocity_with_2d(V, uv1, uv2)
    bwd = ru.correct_velocity_with_2d(V, uv2, uv1)
    # sign of the 2D step flips the in-plane direction (no 180 ambiguity)
    assert fwd[0] > 0 and bwd[0] < 0


def test_correct_velocity_fusion_weights():
    b = ru._normalize([1.0, 0.3, 0.8])
    c = np.array([0.0, 0.0, 3000.0])
    uv1, uv2 = _body_rays(c, b)
    V = 100 * (ru.Rotation.from_rotvec(np.deg2rad(10) * ru._normalize(c))
               .as_matrix() @ b)
    step = np.linalg.norm(np.subtract(uv2, uv1))
    sig_uv = step / 50.0                                 # 2D azimuth ~1.6 deg
    full = ru.correct_velocity_with_2d(V, uv1, uv2)
    zero = ru.correct_velocity_with_2d(V, uv1, uv2, sigma_uv=0.0, sigma_v=0.01)
    keep = ru.correct_velocity_with_2d(V, uv1, uv2, sigma_uv=sig_uv, sigma_v=0.0)
    fused = ru.correct_velocity_with_2d(V, uv1, uv2, sigma_uv=sig_uv,
                                        sigma_v=np.deg2rad(1.6))
    assert np.allclose(zero, full)                       # exact 2D wins
    assert np.allclose(keep, V)                          # exact velocity wins
    # comparable noise: in between, closer to b than V is
    assert 0.5 < _angle_deg(fused, b) < _angle_deg(V, b) - 0.5
    assert np.linalg.norm(fused) == pytest.approx(100.0)


def test_correct_velocity_fusion_reduces_error_under_noise():
    """Statistically: with 3 px / 1 deg noise plain replacement doubles the
    velocity error; the inverse-variance fusion does not."""
    rng = np.random.default_rng(1)
    fx, sp, sv = 58671.0, 3.0, np.deg2rad(1.0)
    e_raw, e_rep, e_fus = [], [], []
    for _ in range(1500):
        b = ru._normalize(rng.normal(size=3))
        c = np.array([0.0, 0.0, rng.uniform(2600, 6200)])
        uv1, uv2 = (u + rng.normal(scale=sp / fx, size=2) for u in _body_rays(c, b))
        axis = ru._normalize(np.cross(b, rng.normal(size=3)))
        V = ru.Rotation.from_rotvec(axis * sv * abs(rng.normal())).as_matrix() @ b
        e_raw.append(_angle_deg(V, b))
        e_rep.append(_angle_deg(ru.correct_velocity_with_2d(V, uv1, uv2), b))
        e_fus.append(_angle_deg(ru.correct_velocity_with_2d(
            V, uv1, uv2, sigma_uv=sp / fx, sigma_v=sv), b))
    assert np.mean(e_rep) > 1.5 * np.mean(e_raw)
    assert np.mean(e_fus) < 1.1 * np.mean(e_raw)


def test_correct_velocity_degenerate_returns_input():
    V = np.array([3.0, 4.0, 10.0])
    assert np.allclose(ru.correct_velocity_with_2d(V, (0.0, 0.0), (0.0, 0.0)), V)
    # velocity along the line of sight: no azimuth to correct
    Vlos = np.array([0.0, 0.0, 5.0])
    assert np.allclose(ru.correct_velocity_with_2d(Vlos, (-1e-3, 0.0), (1e-3, 0.0)),
                       Vlos)


# ── enforce_upright: the flip fix (planar up/down ambiguity) ─────────────────────

def _upright_quad():
    """An upright aircraft in the solver (Y-down) frame: fin toward world-up."""
    c = np.array([5.0, -3.0, 2600.0])
    body = ru._normalize([0.3, 0.1, 1.0])                 # tail -> nose
    wing = ru._normalize(np.cross(body, ru.CAMERA_UP))    # left -> right
    P1 = c - body * 5.0
    P2 = c + body * 5.0
    P3 = c - wing * 20.0
    P4 = c + wing * 20.0
    return P1, P2, P3, P4


def _up_dot(P1, P2, P3, P4):
    z = np.cross(P4 - P3, P2 - P1)
    return float(np.dot(z / np.linalg.norm(z), ru.CAMERA_UP))


def test_enforce_upright_leaves_upright_unchanged():
    P = _upright_quad()
    assert _up_dot(*P) > 0                                 # precondition: upright
    out = ru.enforce_upright(*P)
    for a, b in zip(out, P):
        assert np.allclose(a, b)


def test_enforce_upright_fixes_a_flipped_solution():
    # Knife-edge geometry (body in the image plane, wings along the viewing ray)
    # built with the INVERTED handedness -- the real flips are near edge-on, where
    # the wing depth is ambiguous. enforce_upright must turn it the right way up.
    c = np.array([5.0, -3.0, 2600.0])
    body = ru._normalize([1.0, 0.2, 0.0])                  # tail -> nose
    wing = ru._normalize(np.cross(ru.CAMERA_UP, body))     # inverted handedness
    F1 = c - body * 5.0;  F2 = c + body * 5.0
    F3 = c - wing * 20.0; F4 = c + wing * 20.0
    assert _up_dot(F1, F2, F3, F4) < 0                     # precondition: inverted
    out = ru.enforce_upright(F1, F2, F3, F4)
    assert _up_dot(*out) > 0                               # fixed: fin up again
    # isometry: body kept, wingspan preserved
    assert np.allclose(out[0], F1) and np.allclose(out[1], F2)
    assert np.linalg.norm(out[3] - out[2]) == pytest.approx(
        np.linalg.norm(F4 - F3))


def test_enforce_upright_acts_only_on_the_up_direction():
    """The fix keys off the up-vector only, NOT roll magnitude: a rolled but
    still fin-up aircraft is left untouched (this is why it does not corrupt the
    genuinely high-roll maneuver frames, whose fin still points up)."""
    P1, P2, P3, P4 = _upright_quad()
    c = 0.5 * (P1 + P2); body = ru._normalize(P2 - P1)
    # Roll about the body axis by an angle that keeps the fin above horizontal.
    Rroll = ru.Rotation.from_rotvec(np.deg2rad(40.0) * body).as_matrix()
    roll = lambda P: c + Rroll @ (P - c)
    H1, H2, H3, H4 = P1, P2, roll(P3), roll(P4)
    assert abs(np.degrees(ru.compute_6dof(H1, H2, H3, H4)["roll"])) > 10
    assert _up_dot(H1, H2, H3, H4) > 0                     # still fin-up
    out = ru.enforce_upright(H1, H2, H3, H4)
    for a, b in zip(out, (H1, H2, H3, H4)):
        assert np.allclose(a, b)                           # untouched


def _cross_pose(R, t, L1=10.0, L2=20.0, alpha=0.1):
    yw = (alpha - 0.5) * L1
    loc = np.array([[0.0, -L1 / 2, 0.0], [0.0, L1 / 2, 0.0],
                    [-L2 / 2, yw, 0.0], [L2 / 2, yw, 0.0]])
    return tuple(loc @ R.T + t)


def _inverted_poses(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        R = ru.Rotation.random(random_state=rng).as_matrix()
        t = np.array([rng.uniform(-50, 50), rng.uniform(-50, 50), 3000.0])
        P = _cross_pose(R, t)
        if ru.is_upright(*P) is False:
            out.append(P)
    return out


def test_upright_mirror_is_rigid():
    """The mirror keeps body, wing midpoint, span and wing/body angle exactly
    (the old depth reflection about the BODY centre moved the wing midpoint off
    the body line by metres and broke wing-perpendicular-to-body)."""
    for P1, P2, P3, P4 in _inverted_poses(50):
        Q3, Q4 = ru.upright_mirror(P1, P2, P3, P4)
        b = ru._normalize(P2 - P1)
        assert np.allclose(0.5 * (Q3 + Q4), 0.5 * (P3 + P4))
        assert np.linalg.norm(Q4 - Q3) == pytest.approx(np.linalg.norm(P4 - P3))
        assert np.dot(Q4 - Q3, b) == pytest.approx(np.dot(P4 - P3, b), abs=1e-9)


def test_enforce_upright_output_is_rigid_whenever_it_fires():
    for P in _inverted_poses(200, seed=1):
        out = ru.enforce_upright(*P)
        if np.allclose(out[2], P[2]):
            continue
        assert ru.is_upright(*out)
        assert np.allclose(out[0], P[0]) and np.allclose(out[1], P[1])
        b = ru._normalize(P[1] - P[0])
        w = out[3] - out[2]
        assert abs(np.dot(w, b)) < 1e-9                       # wing still _|_ body
        assert np.linalg.norm(w) == pytest.approx(20.0)
        M = 0.5 * (out[2] + out[3])
        assert np.linalg.norm(np.cross(M - P[0], b)) < 1e-9   # on the body line


def test_enforce_upright_knife_edge_mirror_keeps_projection():
    """Body in the image plane: the mirror is image-equivalent up to a
    second-order perspective term (~0.35 px here), so a 1 px tolerance accepts it."""
    t = np.array([0.0, 0.0, 3000.0])
    body = ru._normalize([1.0, 0.2, 0.0])
    wing = ru._normalize(np.cross(ru.CAMERA_UP, body))       # inverted
    wing = ru._normalize(wing + 0.3 * np.cross(body, wing))  # not exactly edge-on
    R = np.column_stack([wing, body, np.cross(wing, body)])
    P = _cross_pose(R, t)
    assert ru.is_upright(*P) is False
    tol = 1.0 / 58671.0                                      # 1 px
    out = ru.enforce_upright(*P, max_shift=tol)
    assert ru.is_upright(*out)
    proj = lambda X: X[:2] / X[2]
    for a, b in zip(out[2:], P[2:]):
        assert np.linalg.norm(proj(a) - proj(b)) < tol


def test_enforce_upright_keeps_inverted_pose_the_image_supports():
    """Body well out of the image plane: the mirror would move the wingtips by
    many pixels, so with a tolerance the inverted solution is kept."""
    R = ru.Rotation.from_euler("xyz", [30.0, 30.0, 150.0], degrees=True).as_matrix()
    P = _cross_pose(R, np.array([0.0, 0.0, 3000.0]))
    assert ru.is_upright(*P) is False
    cand = ru.upright_mirror(*P)
    assert ru.is_upright(P[0], P[1], *cand)                  # an upright mirror exists
    proj = lambda X: X[:2] / X[2]
    shift = max(np.linalg.norm(proj(c) - proj(p)) for c, p in zip(cand, P[2:]))
    tol = 3 * 3.0 / 58671.0                                   # 3 sigma at 3 px
    assert shift > 10 * tol                                  # ~94 px
    assert ru.is_upright(*ru.enforce_upright(*P))            # no tolerance: mirrored
    out = ru.enforce_upright(*P, max_shift=tol)
    for a, b in zip(out, P):
        assert np.allclose(a, b)


def test_is_upright_degenerate():
    z = np.zeros(3)
    assert ru.is_upright(z, z, z, z) is None
