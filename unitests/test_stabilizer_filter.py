"""Tests for the gimbal-stabilizer filter: filtering a re-pointing (lock-delta)
camera in a world-oriented frame (reconstruction_utils.stabilizer_rotation,
trajectory_filter.filter_scenario's stabilize_rotations, and its GUI wiring)."""
import json
import os

import numpy as np
import pytest

import aircraft_io as aio
import reconstruction_utils as ru
import trajectory_filter as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DELTA_DIR = os.path.join(ROOT, "inputs", "TEST4_with_delta")

CAM = {"fov_X_deg": 0.5, "fov_Y_deg": 0.5, "H_pixels": 512, "W_pixels": 512}
KPS = ("nose", "tail", "left_wing", "right_wing")
F = np.diag([1.0, -1.0, 1.0])     # generator (Y-up) <-> viewer (Y-down)


def _doc_from_pose(center, ypr_deg, body_len=10.0, span=20.0, cross=0.5):
    """A minimal solved document whose Computed solution is the given pose."""
    P = tf.rebuild_keypoints(center, np.deg2rad(ypr_deg), body_len, span, cross)
    doc = {"Camera_parameters": dict(CAM),
           "Coordinates_3D": {}, "Coordinates_2D": {}}
    for k in aio.KEYPOINTS_3D:
        doc["Coordinates_3D"][k] = aio.variant_block(aio.VARIANTS_3D)
    for k in aio.KEYPOINTS_2D:
        doc["Coordinates_2D"][k] = aio.variant_block()
    for k, Pk in zip(aio.KEYPOINTS_3D, P):
        doc["Coordinates_3D"][k]["Computed"] = aio.vec3(Pk)
    return doc


# --------------------------------------------------------------------------- #
# the rotation convention, validated against the dataset's ground truth
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not os.path.isdir(DELTA_DIR),
                    reason="inputs/TEST4_with_delta not present")
def test_stabilizer_rotation_matches_world_gt():
    cv = json.load(open(os.path.join(DELTA_DIR, "TEST4_coords_wrt_camera.json")))["coords_wrt_camera"]
    cw = json.load(open(os.path.join(DELTA_DIR, "TEST4_coords_wrt_world.json")))["coords_wrt_world"]
    g = json.load(open(os.path.join(DELTA_DIR, "TEST4_gimbal_pose.json")))["gimbal_poses"]
    n = min(len(cv), len(cw), len(g))

    # For a stationary camera, world = M @ (viewer-frame cam point) + cam_pos
    # with a single constant cam_pos. The dataset stores camera points in the
    # generator's Y-up frame, so flip Y to the viewer convention first.
    cam_pos = []
    for i in range(0, n, 50):
        M = ru.stabilizer_rotation(g[i]["azimute"], g[i]["altitude"], g[i]["roll"])
        for k in KPS:
            pc = F @ np.asarray(cv[i][k], float)      # -> viewer frame
            cam_pos.append(np.asarray(cw[i][k], float) - M @ pc)
    cam_pos = np.array(cam_pos)
    # The recovered camera position must be constant (stationary gimbal station).
    assert cam_pos.std(axis=0).max() < 1e-2           # metres
    # ... and sit at the battery altitude above the horizontal origin.
    assert abs(cam_pos.mean(axis=0)[2] - 400.0) < 1.0
    assert np.linalg.norm(cam_pos.mean(axis=0)[:2]) < 1.0


# --------------------------------------------------------------------------- #
# stabilize_rotations = identity reduces to plain camera-frame filtering
# --------------------------------------------------------------------------- #
def _repointing_scenario(n=40, jitter=0.0, seed=0):
    """A world-smooth (quadratic) track seen by a re-pointing gimbal.

    Returns (docs, true_cam_center, M_list): the per-frame Computed poses are in
    the (jittery) camera frame; M_list[i] maps that frame to the world frame.
    The camera sits at the world origin, so the camera position is M_i^T @ center.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    # smooth world track (quadratic centre, smooth attitude)
    c_world = np.stack([5000.0 - 3.0 * t,
                        -1000.0 + 2.0 * t + 0.02 * t ** 2,
                        300.0 + 0.5 * t], axis=1)
    yaw, pitch, roll = 10 + 0.4 * t, -3 + 0.05 * t, 1.5 * np.sin(t / 7)
    az = 250.0 + 0.5 * t + (rng.normal(0, jitter, n) if jitter else 0.0)
    el = -3.0 + 0.02 * t + (rng.normal(0, jitter, n) if jitter else 0.0)
    docs, true_cam, Ms = [], [], []
    for i in range(n):
        M = ru.stabilizer_rotation(az[i], el[i], 0.0)
        Ms.append(M)
        R_world = ru.rotation_from_ypr(*np.deg2rad([yaw[i], pitch[i], roll[i]]))
        center_cam = M.T @ c_world[i]
        R_cam = M.T @ R_world
        ypr_cam = np.rad2deg(ru.ypr_from_rotation(R_cam))
        docs.append(_doc_from_pose(center_cam, ypr_cam))
        true_cam.append(center_cam)
    return docs, np.array(true_cam), Ms


def test_identity_stabilization_equals_camera_frame():
    docs_a, _, _ = _repointing_scenario(n=25, jitter=0.0)
    docs_b, _, _ = _repointing_scenario(n=25, jitter=0.0)
    params = {"method": "poly", "window_size": 5, "poly_degree": 2}
    res_none = tf.filter_scenario(docs_a, params)
    res_id = tf.filter_scenario(docs_b, params,
                                stabilize_rotations=[np.eye(3)] * len(docs_b))
    for a, b in zip(res_none, res_id):
        assert (a is None) == (b is None)
        if a is None:
            continue
        assert np.allclose(a["xyz"], b["xyz"], atol=1e-9)
        assert np.allclose(a["ypr_deg"], b["ypr_deg"], atol=1e-9)
        for k in aio.KEYPOINTS_3D:
            assert np.allclose(a["coords_3d"][k], b["coords_3d"][k], atol=1e-9)


# --------------------------------------------------------------------------- #
# the win: stabilization recovers a world-smooth track a re-pointing camera hid
# --------------------------------------------------------------------------- #
def test_stabilization_recovers_track_under_repointing():
    docs, true_cam, Ms = _repointing_scenario(n=40, jitter=0.4, seed=3)
    params = {"method": "poly", "window_size": 7, "poly_degree": 2}

    # OFF: filter the jittery camera-frame track -> smooths away the real
    # (re-pointing) motion, so it drifts from the true camera-frame poses.
    docs_off = [dict(d) for d in docs]
    res_off = tf.filter_scenario(docs_off, params)

    # ON: filter in the world frame (quadratic there) and map back -> reproduces
    # the true camera-frame poses almost exactly.
    res_on = tf.filter_scenario(docs, params, stabilize_rotations=Ms)

    warm = 8   # causal trailing-window warm-up
    err_on = [np.linalg.norm(np.array(res_on[i]["xyz"]) - true_cam[i])
              for i in range(warm, len(docs))]
    err_off = [np.linalg.norm(np.array(res_off[i]["xyz"]) - true_cam[i])
               for i in range(warm, len(docs))]
    assert np.mean(err_on) < 1e-6                     # world track is exact there
    assert np.mean(err_off) > 50 * max(np.mean(err_on), 1e-9)


# --------------------------------------------------------------------------- #
# GUI wiring: build the per-frame rotations from each doc's Gimbal_pose
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not os.path.isdir(DELTA_DIR),
                    reason="inputs/TEST4_with_delta not present")
def test_solve_full_matches_batch_stabilized():
    """Solve Full (OnlineTracker, single causal pass) must equal the manual
    Solve-by-Frame -> Fix Flip -> Rigid Refit -> Filter All sequence, frame for
    frame, with the stabilizer on -- the bug where Solve Full was worse."""
    import copy
    import sys
    sys.path.insert(0, os.path.join(ROOT, "GUI"))
    import viewer
    import main as algo
    import flip_fix as ff
    import rigid_refit as rr
    import online_pipeline as op

    # temporal_outliers is an online-only step the batch path below does not
    # mirror, so pin it off to compare the two solve paths like for like.
    ap = algo.algo_params(override={"input_noisy": False,
                                    "use_stabilizer_filter": True,
                                    "temporal_outliers": False})
    fp = tf.filter_params()
    scn = viewer.load_scenario(DELTA_DIR)
    n = min(scn["n"], 60)
    base = [viewer.scenario_doc(scn, i) for i in range(n)]

    batch = [copy.deepcopy(d) for d in base]
    for d in batch:
        algo.solve_document(d, params=ap)
    ff.fix_flips(batch, params=dict(ff.FLIP_PARAMS))
    rr.refit_scenario(batch, params={"history_frames": fp["refit_history_frames"]})
    tf.filter_scenario(batch, fp,
                       stabilize_rotations=tf.stabilize_rotations_from_docs(batch))

    online = [copy.deepcopy(d) for d in base]
    op.OnlineTracker(algo_params=ap, filter_overrides=fp).run(online)

    assert tf.stabilize_rotations_from_docs(batch) is not None   # really stabilized
    for i, (a, b) in enumerate(zip(batch, online)):
        fa, fb = a.get("Filtered"), b.get("Filtered")
        assert (fa is None) == (fb is None), f"frame {i}: Filtered presence"
        if fa is None:
            continue
        assert np.allclose(fa["xyz"], fb["xyz"], atol=1e-6), f"frame {i}: xyz"
        d = np.abs(np.array(fa["ypr_deg"]) - np.array(fb["ypr_deg"])) % 360.0
        assert np.max(np.minimum(d, 360.0 - d)) < 1e-4, f"frame {i}: ypr"


def test_stabilize_rotations_from_docs():
    docs, _, Ms = _repointing_scenario(n=6, jitter=0.0)
    # no gimbal pose attached yet -> None (fall back to camera-frame filtering)
    assert tf.stabilize_rotations_from_docs(docs) is None
    for d, M, i in zip(docs, Ms, range(len(docs))):
        d["Gimbal_pose"] = {"azimute": 250.0 + 0.5 * i,
                            "altitude": -3.0 + 0.02 * i, "roll": 0.0}
    built = tf.stabilize_rotations_from_docs(docs)
    assert built is not None and len(built) == len(docs)
    for R, M in zip(built, Ms):
        assert np.allclose(R, M, atol=1e-12)
