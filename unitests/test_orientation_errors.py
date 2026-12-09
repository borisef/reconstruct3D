"""Tests for main.orientation_errors_deg (geometric attitude error)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import main as algo


def _kp(P1, P2, P3, P4, variant):
    """Build a Coordinates_3D-style {el: {variant: {X,Y,Z}}} fragment."""
    names = ["P1_tail", "P2_nose", "P3_left_wing", "P4_right_wing"]
    out = {}
    for name, P in zip(names, (P1, P2, P3, P4)):
        out[name] = {variant: {"X": float(P[0]), "Y": float(P[1]),
                               "Z": float(P[2])}}
    return out


def _doc(gt_pts, comp_pts):
    c3d = _kp(*gt_pts, "GT")
    comp = _kp(*comp_pts, "Computed")
    for name in c3d:
        c3d[name].update(comp[name])
    return {"Coordinates_3D": c3d}


# Canonical aircraft: body along Y (tail->nose), wings along X.
GT = (np.array([0, -1.0, 0]), np.array([0, 1.0, 0]),
      np.array([-1.0, 0, 0]), np.array([1.0, 0, 0]))


def _rotate(pts, R):
    return tuple(R @ p for p in pts)


def test_none_without_computed():
    c3d = _kp(*GT, "GT")
    assert algo.orientation_errors_deg({"Coordinates_3D": c3d}) is None

def test_zero_error_for_identical_pose():
    err = algo.orientation_errors_deg(_doc(GT, GT))
    assert err["body_angle"] == pytest.approx(0.0, abs=1e-9)
    assert err["roll"] == pytest.approx(0.0, abs=1e-9)

def test_body_angle_matches_known_tilt():
    # Rotate the body axis by 10° about Z (yaw): pure body-angle error, no roll.
    R = Rotation.from_euler("z", 10, degrees=True).as_matrix()
    err = algo.orientation_errors_deg(_doc(GT, _rotate(GT, R)))
    assert err["body_angle"] == pytest.approx(10.0, abs=1e-6)
    assert err["roll"] == pytest.approx(0.0, abs=1e-6)

def test_roll_matches_known_twist():
    # Rotate about Y (the body axis): pure roll, no body-angle change.
    R = Rotation.from_euler("y", 25, degrees=True).as_matrix()
    err = algo.orientation_errors_deg(_doc(GT, _rotate(GT, R)))
    assert err["body_angle"] == pytest.approx(0.0, abs=1e-6)
    assert err["roll"] == pytest.approx(25.0, abs=1e-6)
