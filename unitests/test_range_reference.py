"""Range reference: D measured to the body midpoint vs to the wing midpoint."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import main as algo
import reconstruction_utils as ru
from joint_solver import solve_joint
from viewer import scenario_range_reference

L1, L2 = 10.0, 20.0
F, CX, CY = 5000.0, 256.0, 256.0


def _cross(alpha):
    yw = (alpha - 0.5) * L1
    return np.array([[0.0, -L1 / 2, 0.0], [0.0, L1 / 2, 0.0],
                     [-L2 / 2, yw, 0.0], [L2 / 2, yw, 0.0]])


def _scene(alpha, seed, D=3000.0):
    """Exact cross whose WING midpoint is at range D; V along the body."""
    rng = np.random.default_rng(seed)
    R = Rotation.random(random_state=rng).as_matrix()
    c = np.array([0.01, -0.02, 1.0])
    W = D * c / np.linalg.norm(c)
    loc = _cross(alpha)
    P = (loc - 0.5 * (loc[2] + loc[3])) @ R.T + W
    uv = P[:, :2] / P[:, 2:3]
    return P, uv, R[:, 1], D


def _args(uv):
    return [x for p in uv for x in p]


@pytest.mark.parametrize("seed", range(4))
def test_joint_solution_wing_center_exact(seed):
    P, uv, V, D = _scene(0.2, seed)
    est = np.array(ru.joint_solution(*_args(uv), V, D,
                                     range_reference="wing_center"))
    assert np.allclose(est, P, atol=1e-5)


def test_joint_solution_wrong_reference_is_biased():
    P, uv, V, D = _scene(0.2, 0)
    est = np.array(ru.joint_solution(*_args(uv), V, D,
                                     range_reference="body_center"))
    assert np.max(np.linalg.norm(est - P, axis=1)) > 0.5


def test_joint_solution_rejects_unknown_reference():
    P, uv, V, D = _scene(0.2, 0)
    with pytest.raises(ValueError):
        ru.joint_solution(*_args(uv), V, D, range_reference="nose")


@pytest.mark.parametrize("seed", range(4))
def test_solve_joint_wing_center_exact(seed):
    P, uv, V, D = _scene(0.2, seed)
    kp = uv * F + np.array([CX, CY])
    res = solve_joint(kp, V, D, F, CX, CY, range_reference="wing_center")
    assert np.allclose(res["P"], P, atol=1e-3)
    assert np.allclose(res["t"], 0.5 * (P[0] + P[1]), atol=1e-3)
    assert np.linalg.norm(res["t_ref"]) == pytest.approx(D, abs=1e-3)
    assert res["range_reference"] == "wing_center"


def test_solve_joint_rejects_unknown_reference():
    P, uv, V, D = _scene(0.2, 0)
    with pytest.raises(ValueError):
        solve_joint(uv * F + CX, V, D, F, CX, CY, range_reference="tail")


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_body_range_from_wing_range(seed, alpha):
    P, uv, V, D = _scene(alpha, seed)
    (u1, v1), (u2, v2) = uv[0], uv[1]

    def body_fn(Db):
        return ru.body_solution1(u1, v1, u2, v2, V, Db)

    Db = ru.body_range_from_wing_range(body_fn, P[2], P[3], D)
    assert Db == pytest.approx(np.linalg.norm(0.5 * (P[0] + P[1])), abs=1e-4)
    P1, P2 = body_fn(Db)
    assert np.allclose(P1, P[0], atol=1e-4)
    assert np.allclose(P2, P[1], atol=1e-4)


def test_range_reference_resolution():
    assert algo.range_reference({}, {"range_reference": "auto"}) == "body_center"
    assert algo.range_reference({"Range_reference": "wing_center"},
                                {"range_reference": "auto"}) == "wing_center"
    assert algo.range_reference({"Range_reference": "wing_center"},
                                {"range_reference": "body_center"}) == "body_center"
    with pytest.raises(ValueError):
        algo.range_reference({}, {"range_reference": "bogus"})


def test_default_param_is_auto():
    assert algo.DEFAULT_ALGO_PARAMS["range_reference"] == "auto"
    with pytest.raises(ValueError):
        algo.algo_params(None, {"range_reference": "bogus"})


def test_scenario_range_reference():
    coords = {"tail": [0, -5, 100], "nose": [0, 5, 100],
              "left_wing": [-10, -3, 100], "right_wing": [10, -3, 100]}
    assert scenario_range_reference({**coords, "center": [0, -3, 100]}) == "wing_center"
    assert scenario_range_reference({**coords, "center": [0, 0, 100]}) == "body_center"
    assert scenario_range_reference(coords) is None


# ---- alpha at its bound is soft: alpha/L1 flagged, the rest kept ----------

F_TELE = 60000.0     # keeps body/wing above the 120 px observability gates


@pytest.mark.parametrize("seed", [0, 3, 4])
@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_alpha_at_bound_is_soft(seed, alpha):
    P, uv, V, D = _scene(alpha, seed)
    kp = uv * F_TELE + np.array([CX, CY])
    # pin alpha_range to [0, 1] so the scene's alpha (0.0 / 1.0) sits on a bound
    # regardless of the solver default (which now widens to [-1, 1]).
    res = solve_joint(kp, V, D, F_TELE, CX, CY, range_reference="wing_center",
                      alpha_range=(0.0, 1.0))
    assert res["alpha_at_bound"]
    assert not res["reject"]
    assert "BOUND_ACTIVE" not in res["hard_reasons"]
    assert "ALPHA_AT_BOUND" in res["soft_reasons"]
    u = res["usable"]
    assert not u["alpha"] and not u["L1"]
    assert u["rotation"] and u["position"] and u["L2"]
    assert np.allclose(res["P"], P, atol=1e-3)


def test_size_bound_is_still_hard():
    P, uv, V, D = _scene(0.2, 0)
    kp = uv * F_TELE + np.array([CX, CY])
    res = solve_joint(kp, V, D, F_TELE, CX, CY, range_reference="wing_center",
                      L1_range=(11.0, 30.0))
    assert res["size_at_bound"]
    assert res["reject"]
    assert "BOUND_ACTIVE" in res["hard_reasons"]


def test_interior_alpha_has_no_bound_flag():
    P, uv, V, D = _scene(0.2, 0)
    kp = uv * F_TELE + np.array([CX, CY])
    res = solve_joint(kp, V, D, F_TELE, CX, CY, range_reference="wing_center")
    assert not res["at_bound"]
    assert "ALPHA_AT_BOUND" not in res["soft_reasons"]
    assert all(res["usable"].values())
