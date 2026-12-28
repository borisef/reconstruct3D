"""Tests for the scenario->replay export (scenario_to_replay.py) and the viewer's
Save Replay button.

Covers the geometry helpers (rigid/similarity fits, rotation vector, synthetic
fin), the world-frame CSV builder (fixed camera + moving aircraft, the noisy
optical-axis boresight, the common-centre enlargement, the prototype mesh), the
camera-frame ``convert`` path, and the viewer helpers used by the button.
"""
import csv
import os
import types

import numpy as np
import pytest
import matplotlib.pyplot as plt

import scenario_to_replay as s2r
from viewer import AircraftViewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "inputs", "aircraft_input.json")
TEST5 = os.path.join(ROOT, "inputs", "TEST5_orlan_with_delta")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _rot_z(deg):
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _unpack(points_str):
    """'x y z|...' -> (N, 3) array."""
    return np.array([[float(x) for x in chunk.split()]
                     for chunk in points_str.split("|")])


def _poses_by_pid(rows):
    out = {}
    for r in rows:
        out.setdefault(int(r["primitive_id"]), []).append(r)
    return out


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def test_rigid_fit_recovers_rotation_and_translation():
    R = _rot_z(37.0)
    t = np.array([10.0, -5.0, 3.0])
    src = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3], [1, 1, 1], [2, -1, 0.5]],
                   float)
    dst = src @ R.T + t
    Rf, tf = s2r.rigid_fit(src, dst)
    np.testing.assert_allclose(Rf, R, atol=1e-9)
    np.testing.assert_allclose(tf, t, atol=1e-9)


def test_similarity_fit_recovers_scale():
    R = _rot_z(-20.0)
    t = np.array([2.0, 7.0, -1.0])
    s = 4.5
    src = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
    dst = s * (src @ R.T) + t
    sf, Rf, tf = s2r.similarity_fit(src, dst)
    assert sf == pytest.approx(s, abs=1e-6)
    np.testing.assert_allclose(Rf, R, atol=1e-6)
    np.testing.assert_allclose(tf, t, atol=1e-5)


def test_rotvec_for_known_rotation():
    # 90 deg about +z -> rotvec = (0, 0, pi/2)
    rv = s2r._rotvec(_rot_z(90.0))
    np.testing.assert_allclose(rv, [0.0, 0.0, np.pi / 2], atol=1e-9)
    # identity -> zero
    np.testing.assert_allclose(s2r._rotvec(np.eye(3)), [0, 0, 0], atol=1e-12)


def test_fin_tip_points_up_and_inverts_when_flipped():
    pts = {"tail": [0, -1, 0], "nose": [0, 1, 0],
           "left_wing": [-1, 0, 0], "right_wing": [1, 0, 0]}
    tip = s2r._fin_tip(pts, 1.0)
    assert tip[2] == pytest.approx(1.0)          # fin points +z (up)
    # swapping the wings flips the reconstructed "up" -> fin points down
    flipped = dict(pts, left_wing=[1, 0, 0], right_wing=[-1, 0, 0])
    assert s2r._fin_tip(flipped, 1.0)[2] == pytest.approx(-1.0)


def test_fin_tip_degenerate_returns_tail():
    # collinear points (no wing span) -> fall back to the tail
    pts = {"tail": [0, 0, 0], "nose": [0, 1, 0],
           "left_wing": [0, 0.5, 0], "right_wing": [0, 0.5, 0]}
    np.testing.assert_allclose(s2r._fin_tip(pts, 2.0), [0, 0, 0])


def test_pack_formats_points():
    assert s2r._pack([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]) == \
        "0.000000 1.000000 2.000000|3.000000 4.000000 5.000000"


def test_prototype_points_preserve_body_length():
    sol = {"tail": np.array([0.0, -3.0, 100.0]),
           "nose": np.array([0.0, 3.0, 100.0]),
           "left_wing": np.array([5.0, 0.0, 100.0]),
           "right_wing": np.array([-5.0, 0.0, 100.0])}
    pp = s2r._prototype_points(sol, L1=10.0, L2=8.0, alpha=0.5)
    assert set(pp) == set(s2r.SOL_KP)
    assert np.linalg.norm(pp["nose"] - pp["tail"]) == pytest.approx(10.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# world-frame builder
# --------------------------------------------------------------------------- #
def _world_frame(t, cam_pos, cam_R, center, *, solution=None, mesh=None):
    gt = {"tail": center + [0, -1, 0], "nose": center + [0, 1, 0],
          "left_wing": center + [-1, 0, 0], "right_wing": center + [1, 0, 0],
          "tail_top": center + [0, -1, 0.3], "center": center}
    return {"t": t, "cam_pos": np.asarray(cam_pos, float), "cam_R": cam_R,
            "gt": {k: np.asarray(v, float) for k, v in gt.items()},
            "solution": solution, "prototype": None, "mesh": mesh}


def test_world_replay_camera_fixed_aircraft_moves(tmp_path):
    cam_pos = np.array([0.0, 0.0, 10.0])
    frames = [_world_frame(0.0, cam_pos, np.eye(3), np.array([0.0, 0.0, 500.0])),
              _world_frame(1.0, cam_pos, _rot_z(5.0),
                           np.array([100.0, 50.0, 480.0]))]
    s2r.build_world_replay(frames, str(tmp_path))
    prims = {int(r["id"]): r for r in _read_csv(tmp_path / "primitives.csv")}
    assert prims[s2r.ID_CAMERA]["type"] == "polyline"
    poses = _poses_by_pid(_read_csv(tmp_path / "poses.csv"))
    # camera apex (first pyramid vertex) is the fixed battery position
    apex0 = _unpack(poses[s2r.ID_CAMERA][0]["points"])[0]
    apex1 = _unpack(poses[s2r.ID_CAMERA][1]["points"])[0]
    np.testing.assert_allclose(apex0, cam_pos, atol=1e-6)
    np.testing.assert_allclose(apex1, cam_pos, atol=1e-6)
    # GT skeleton centre (mean of tail/nose) moves between the two frames
    def _c(row):
        p = _unpack(row["points"])
        return 0.5 * (p[0] + p[1])
    assert np.linalg.norm(_c(poses[s2r.ID_GT][1]) - _c(poses[s2r.ID_GT][0])) > 1.0


def test_world_replay_optical_axis_follows_boresight(tmp_path):
    # Camera tilted off the line-of-sight: the axis endpoint must reflect the
    # boresight (R @ +z), not sit exactly on the aircraft centre.
    cam_pos = np.array([0.0, 0.0, 0.0])
    center = np.array([0.0, 0.0, 100.0])
    R = _rot_z(0.0).copy()
    R = np.array([[1, 0, 0], [0, np.cos(0.05), -np.sin(0.05)],
                  [0, np.sin(0.05), np.cos(0.05)]])  # small tilt about x
    frames = [_world_frame(0.0, cam_pos, R, center)]
    s2r.build_world_replay(frames, str(tmp_path), aircraft_scale=100.0)
    poses = _poses_by_pid(_read_csv(tmp_path / "poses.csv"))
    end = _unpack(poses[s2r.ID_AXIS][0]["points"])[1]
    # endpoint is off the true centre (boresight miss, enlarged)
    assert np.linalg.norm(end - center) > 1.0


def _pyr_dir(row):
    p = _unpack(row["points"])
    d = p[1:].mean(axis=0) - p[0]               # apex -> base centre
    return d / np.linalg.norm(d)


def _axis_dir(row):
    p = _unpack(row["points"])
    d = p[1] - p[0]
    return d / np.linalg.norm(d)


def _tilt_x(rad):
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


@pytest.mark.parametrize("a, b", [([0, 0, 1], [0.3, -0.2, 1.0]),
                                  ([1, 2, 3], [1, 2, 3]),
                                  ([0, 0, 1], [0, 0, -1]),
                                  ([1, 0, 0], [-1, 0, 0])])
def test_align_rotation_maps_a_onto_b(a, b):
    Ra = s2r._align_rotation(a, b)
    a, b = np.asarray(a, float), np.asarray(b, float)
    np.testing.assert_allclose(Ra @ (a / np.linalg.norm(a)),
                               b / np.linalg.norm(b), atol=1e-9)
    np.testing.assert_allclose(Ra.T @ Ra, np.eye(3), atol=1e-9)
    assert np.linalg.det(Ra) == pytest.approx(1.0)


def test_world_replay_pyramid_points_along_drawn_axis(tmp_path):
    # The pyramid must turn with the drawn (enlarged-miss) optical axis, not
    # follow the GT centre along the tiny true boresight.
    cam_pos = np.zeros(3)
    center = np.array([0.0, 0.0, 1000.0])
    frames = [_world_frame(float(k), cam_pos, _tilt_x(m), center)
              for k, m in enumerate((0.0, 1e-4, -1e-4))]
    s2r.build_world_replay(frames, str(tmp_path), aircraft_scale=200.0)
    poses = _poses_by_pid(_read_csv(tmp_path / "poses.csv"))
    pyr = [_pyr_dir(r) for r in poses[s2r.ID_CAMERA]]
    axs = [_axis_dir(r) for r in poses[s2r.ID_AXIS]]
    for p, a in zip(pyr, axs):
        np.testing.assert_allclose(p, a, atol=1e-9)
    # a ±1e-4 rad miss enlarged x200 is ±0.02 rad: frames 1 -> 2 turn 0.04 rad
    turn = np.arccos(np.clip(np.dot(pyr[1], pyr[2]), -1, 1))
    assert turn == pytest.approx(0.04, rel=0.05)
    for r in poses[s2r.ID_CAMERA]:                # apex stays at the camera
        np.testing.assert_allclose(_unpack(r["points"])[0], cam_pos, atol=1e-9)


def test_world_replay_pyramid_keeps_gimbal_roll(tmp_path):
    # Rolling the camera about its boresight (no miss) rolls the pyramid base.
    cam_pos = np.zeros(3)
    center = np.array([0.0, 0.0, 1000.0])
    frames = [_world_frame(0.0, cam_pos, np.eye(3), center),
              _world_frame(1.0, cam_pos, _rot_z(30.0), center)]
    s2r.build_world_replay(frames, str(tmp_path))
    poses = _poses_by_pid(_read_csv(tmp_path / "poses.csv"))
    c0 = _unpack(poses[s2r.ID_CAMERA][0]["points"])[1]
    c1 = _unpack(poses[s2r.ID_CAMERA][1]["points"])[1]
    np.testing.assert_allclose(c1, _rot_z(30.0) @ c0, atol=1e-6)


def test_world_replay_solution_has_fin(tmp_path):
    cam_pos = np.array([0.0, 0.0, 10.0])
    center = np.array([0.0, 0.0, 500.0])
    sol = {"tail": center + [0, -1, 0], "nose": center + [0, 1, 0],
           "left_wing": center + [-1, 0, 0], "right_wing": center + [1, 0, 0]}
    frames = [_world_frame(0.0, cam_pos, np.eye(3), center,
                           solution={k: np.asarray(v, float)
                                     for k, v in sol.items()})]
    s2r.build_world_replay(frames, str(tmp_path))
    prims = {int(r["id"]): r for r in _read_csv(tmp_path / "primitives.csv")}
    assert prims[s2r.ID_SOL]["edges"] == "0-1|2-3|0-4"   # fuselage, wing, fin
    poses = _poses_by_pid(_read_csv(tmp_path / "poses.csv"))
    assert _unpack(poses[s2r.ID_SOL][0]["points"]).shape == (5, 3)  # fin vertex


def test_world_replay_mesh_primitive(tmp_path):
    cam_pos = np.array([0.0, 0.0, 10.0])
    center = np.array([0.0, 0.0, 500.0])
    sol = {k: np.asarray(center + v, float) for k, v in
           {"tail": [0, -1, 0], "nose": [0, 1, 0],
            "left_wing": [-1, 0, 0], "right_wing": [1, 0, 0]}.items()}
    local = {"nose": [0, 0, 1.0], "tail": [0, 0, -1.0],
             "left_wing": [1.0, 0, 0], "right_wing": [-1.0, 0, 0]}
    mesh = {"name": "orlan", "mesh_path": "/some/orlan.obj",
            "local": {k: np.asarray(v, float) for k, v in local.items()}}
    frames = [_world_frame(0.0, cam_pos, np.eye(3), center,
                           solution=sol, mesh=mesh)]
    s2r.build_world_replay(frames, str(tmp_path))
    prims = {int(r["id"]): r for r in _read_csv(tmp_path / "primitives.csv")}
    mrow = prims[s2r.ID_MESH_BASE]
    assert mrow["type"] == "mesh" and mrow["mesh_path"] == "/some/orlan.obj"
    assert float(mrow["scale"]) > 0
    poses = _poses_by_pid(_read_csv(tmp_path / "poses.csv"))
    mpose = poses[s2r.ID_MESH_BASE][0]
    assert mpose["points"] == "" and mpose["tx"] != ""   # posed via tx/rx, not points


# --------------------------------------------------------------------------- #
# camera-frame convert (CLI path)
# --------------------------------------------------------------------------- #
def test_convert_camera_frame_minimal():
    doc = {
        "camera": {"H": 512, "W": 512, "FOV_H": 10.0, "FOV_V": 10.0},
        "coords_wrt_camera": [
            {"id": i, "nose": [1, 0, 1000], "tail": [-1, 0, 1000],
             "left_wing": [0, 1, 1000], "right_wing": [0, -1, 1000],
             "tail_top": [-1, 0.5, 1000], "center": [0, 0, 1000]}
            for i in range(2)],
        "computed_coord_wrt_camera": [
            {"id": i, "tail": [-1, 0, 1001], "nose": [1, 0, 1001],
             "left_wing": [0, 1, 1001], "right_wing": [0, -1, 1001]}
            for i in range(2)],
    }
    args = types.SimpleNamespace(metric=False, source="auto", stride=1,
                                 no_prototype=True, fps=20.0, radius=0.0)
    prims, poses = s2r.convert(doc, args)
    labels = {p["label"] for p in prims}
    assert {"camera", "optical axis", "GT"} <= labels
    assert len(poses) > 0


def test_convert_requires_camera_block():
    args = types.SimpleNamespace(metric=False, source="auto", stride=1,
                                 no_prototype=True, fps=20.0, radius=0.0)
    with pytest.raises(ValueError):
        s2r.convert({"coords_wrt_camera": []}, args)


# --------------------------------------------------------------------------- #
# viewer helpers used by the Save Replay button
# --------------------------------------------------------------------------- #
def test_replay_stride_rule():
    f = AircraftViewer._replay_stride
    assert f(100) == 1
    assert f(AircraftViewer.REPLAY_MAX_FRAMES) == 1            # cap -> no stride
    assert f(AircraftViewer.REPLAY_MAX_FRAMES + 1) == 2        # just over -> 2
    assert f(3 * AircraftViewer.REPLAY_MAX_FRAMES) == 3


def test_frame_solution_points_reads_computed_and_filtered():
    doc = {"Coordinates_3D": {
        "P1_tail": {"Computed": {"X": 1, "Y": 2, "Z": 3}},
        "P2_nose": {"Computed": {"X": 4, "Y": 5, "Z": 6}},
        "P3_left_wing": {"Computed": {"X": 7, "Y": 8, "Z": 9}},
        "P4_right_wing": {"Computed": {"X": 10, "Y": 11, "Z": 12}}}}
    obj = AircraftViewer.__new__(AircraftViewer)
    pts = AircraftViewer._frame_solution_points(obj, doc, prefer_filtered=False)
    assert set(pts) == {"tail", "nose", "left_wing", "right_wing"}
    np.testing.assert_allclose(pts["tail"], [1, 2, 3])
    # missing Computed -> None
    doc["Coordinates_3D"]["P1_tail"] = {}
    assert AircraftViewer._frame_solution_points(obj, doc, False) is None


def test_frame_solution_points_prefers_filtered():
    doc = {"Coordinates_3D": {k: {"Computed": {"X": 0, "Y": 0, "Z": 0}}
                              for k in ("P1_tail", "P2_nose",
                                        "P3_left_wing", "P4_right_wing")},
           "Filtered": {"coords_3d": {"P1_tail": [1, 1, 1], "P2_nose": [2, 2, 2],
                                      "P3_left_wing": [3, 3, 3],
                                      "P4_right_wing": [4, 4, 4]}}}
    obj = AircraftViewer.__new__(AircraftViewer)
    pts = AircraftViewer._frame_solution_points(obj, doc, prefer_filtered=True)
    np.testing.assert_allclose(pts["nose"], [2, 2, 2])


def test_prototype_mesh_info_reads_model(tmp_path):
    obj_path = tmp_path / "m.obj"
    obj_path.write_text("v 0 0 0\n")
    model = tmp_path / "m.json"
    model.write_text(
        '{"Aircraft_Mesh":[{"mesh_path":"%s",'
        '"nose":[0,0,1],"tail":[0,0,-1],'
        '"left_wing":[1,0,0],"right_wing":[-1,0,0]}]}' % obj_path)
    obj = AircraftViewer.__new__(AircraftViewer)
    obj._prototypes = [{"name": "m", "path": str(model)}]
    info = AircraftViewer._prototype_mesh_info(obj, "m")
    assert info is not None and info["mesh_path"] == str(obj_path)
    assert set(info["local"]) == {"nose", "tail", "left_wing", "right_wing"}
    # unknown name -> None (and cached)
    assert AircraftViewer._prototype_mesh_info(obj, "nope") is None


# --------------------------------------------------------------------------- #
# end-to-end through the button (small slice of the real TEST5 dataset)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not os.path.isdir(TEST5), reason="TEST5 dataset not present")
def test_save_replay_button_world_scene(tmp_path):
    import json
    import main as algo
    from viewer import load_scenario, scenario_doc
    scn = load_scenario(TEST5)
    n = 4
    docs = []
    ap = algo.algo_params(override={"input_noisy": False})
    for i in range(n):
        d = scenario_doc(scn, i)
        algo.solve_document(d, params=ap, weights=algo.weight_params())
        docs.append(d)
    scn["docs"] = docs
    scn["n"] = n
    scn["filtered"] = False

    v = AircraftViewer(INPUT)
    v.build_figure()
    v._scenario = scn
    try:
        v._on_save_scenario_to_replay(outdir=str(tmp_path))
    finally:
        plt.close(v.fig)
    rows = _read_csv(tmp_path / "poses.csv")
    poses = _poses_by_pid(rows)
    # camera fixed, aircraft (GT) moving, solution present with a fin
    apex = [_unpack(r["points"])[0] for r in poses[s2r.ID_CAMERA]]
    assert np.ptp(np.array(apex), axis=0).max() < 1.0          # camera ~fixed
    assert _unpack(poses[s2r.ID_SOL][0]["points"]).shape == (5, 3)
    gt_c = [0.5 * (_unpack(r["points"])[0] + _unpack(r["points"])[1])
            for r in poses[s2r.ID_GT]]
    assert np.linalg.norm(np.array(gt_c)[-1] - np.array(gt_c)[0]) > 1.0
