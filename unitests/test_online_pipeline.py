"""The single-pass real-time pipeline (online_pipeline.OnlineTracker) must
reproduce the batch four-pass pipeline (Solve by Frame -> Fix Flip -> Rigid
Refit -> Filter All) frame for frame, for every filter configuration."""
import copy
import os

import numpy as np
import pytest

import aircraft_io as aio
import main as algo
import flip_fix as ff
import rigid_refit as rr
import trajectory_filter as tf
import online_pipeline as op
import temporal_outliers as to

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "inputs", "aircraft_input.json")
ALGO = {"head_tail_solution": "joint constrained", "input_noisy": True}


def _scenario(n=24, sigma_px=1.0):
    """n per-frame documents: the real input doc with its own 2D-keypoint noise
    (a different seed per frame, so the solved poses -- and thus the filter --
    actually move)."""
    base = aio.load_json(INPUT)
    docs = []
    for i in range(n):
        d = copy.deepcopy(base)
        rng = np.random.default_rng(1000 + i)
        for k in aio.KEYPOINTS_2D:
            g = d["Coordinates_2D"][k]["GT"]
            d["Coordinates_2D"][k]["Noisy_GT"] = aio.vec2(
                np.array([g["u"], g["v"]]) + rng.normal(0.0, sigma_px, size=2))
        d["Time_stamp"] = float(i)
        docs.append(d)
    return docs


def _run_batch(docs, fp, ap=ALGO):
    """The GUI's four batch buttons: Solve by Frame -> Fix Flip -> Rigid Refit ->
    Filter All. Mirrors GUI.viewer so the equivalence test covers what the user
    actually runs: causal temporal detection up front (when on) and the gimbal
    stabilizer in Filter All (when on)."""
    if ap.get("temporal_outliers"):
        src = "Noisy_GT" if ap.get("input_noisy", True) else "GT"
        to.detect_in_docs(docs, sigma_px=float(ap.get("sigma_px", 1.0)),
                          threshold_sigma=float(ap.get("temporal_outlier_sigma", 6.0)),
                          source=src)
    else:
        for d in docs:
            d["Temporal_outliers_2D"] = []
    for d in docs:
        algo.solve_document(d, params=ap)
    ff.fix_flips(docs, params=dict(ff.FLIP_PARAMS))
    rr.refit_scenario(docs, params={"history_frames": fp["refit_history_frames"]})
    stab = (tf.stabilize_rotations_from_docs(docs)
            if ap.get("use_stabilizer_filter") else None)
    tf.filter_scenario(docs, fp, stabilize_rotations=stab)


def _scenario_outliers(n=30, sigma_px=1.5, outlier_frames=(7, 15, 22), gimbal=False):
    """Like _scenario but with a gross nose outlier on a few frames (to exercise
    temporal detection) and optional per-frame Gimbal_pose (for the stabilizer)."""
    docs = _scenario(n=n, sigma_px=sigma_px)
    for i, d in enumerate(docs):
        if i in outlier_frames:
            d["Coordinates_2D"]["p2_nose"]["Noisy_GT"]["u"] += 40.0
        if gimbal:
            d["Gimbal_pose"] = {"azimute": 2.0 * i, "altitude": 1.0 * i, "roll": 0.0}
    return docs


CONFIGS = {
    "default": {},
    "los": {"position_noise_model": "los"},
    "poly": {"method": "poly"},
    "euler": {"orientation_model": "euler"},
    "geom_filter": {"geometry_mode": "filter"},
    "geom_per_frame": {"geometry_mode": "per_frame"},
    "exclude": {"unusable_policy": "exclude"},
    "ignore": {"unusable_policy": "ignore"},
    "partial": {"channels": "x,y,yaw"},
    "no_fill": {"fill_rejected": False},
    "refit_window": {"refit_history_frames": 8},
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_online_matches_batch(name):
    cfg = CONFIGS[name]
    fp = tf.filter_params(override=cfg)
    base = _scenario()
    a, b = copy.deepcopy(base), copy.deepcopy(base)

    _run_batch(a, fp)
    op.run_online(b, algo_params=ALGO, filter_overrides=cfg)

    for i, (da, db) in enumerate(zip(a, b)):
        Pa, Pb = ff._points(da), ff._points(db)
        assert (Pa is None) == (Pb is None), f"{name} frame {i}: Computed presence"
        if Pa is not None:                       # Computed is bit-for-bit equal
            assert np.allclose(Pa, Pb, atol=1e-9, rtol=0), \
                f"{name} frame {i}: Computed keypoints differ"
        assert bool((da.get("Rejection") or {}).get("reject")) == \
            bool((db.get("Rejection") or {}).get("reject"))
        assert bool((da.get("Flip_fix") or {}).get("switched")) == \
            bool((db.get("Flip_fix") or {}).get("switched"))
        assert (da.get("Rigid_refit") is None) == (db.get("Rigid_refit") is None)

        fa, fb = da.get("Filtered"), db.get("Filtered")
        assert (fa is None) == (fb is None), f"{name} frame {i}: Filtered presence"
        if fa is not None:
            assert fa["source"] == fb["source"]
            assert np.allclose(fa["xyz"], fb["xyz"], atol=1e-6, rtol=0), \
                f"{name} frame {i}: Filtered xyz differ"
            ya, yb = np.array(fa["ypr_deg"]), np.array(fb["ypr_deg"])
            d = np.abs(ya - yb) % 360.0
            assert np.max(np.minimum(d, 360.0 - d)) < 1e-4, \
                f"{name} frame {i}: Filtered ypr differ"


# The invariant must also hold across ALGORITHM parameters, not just filter
# configs -- in particular temporal_outliers, which runs only in the online pass
# and once broke the identity (Solve by Frame did not detect/drop them).
ALGO_CONFIGS = {
    "base":            (dict(ALGO), False),
    "temporal":        (dict(ALGO, temporal_outliers=True), False),
    "outlier_robust":  (dict(ALGO, outlier_mode="robust"), False),
    "outlier_drop":    (dict(ALGO, outlier_mode="drop"), False),
    "stabilizer":      (dict(ALGO, use_stabilizer_filter=True), True),
    "temporal+stab":   (dict(ALGO, temporal_outliers=True,
                             use_stabilizer_filter=True), True),
    "clean_input":     (dict(ALGO, input_noisy=False), False),
}


@pytest.mark.parametrize("name", list(ALGO_CONFIGS))
def test_online_matches_batch_algo_params(name):
    ap, gimbal = ALGO_CONFIGS[name]
    fp = tf.filter_params()
    base = _scenario_outliers(gimbal=gimbal)
    a, b = copy.deepcopy(base), copy.deepcopy(base)

    _run_batch(a, fp, ap=ap)
    op.run_online(b, algo_params=ap)

    for i, (da, db) in enumerate(zip(a, b)):
        Pa, Pb = ff._points(da), ff._points(db)
        assert (Pa is None) == (Pb is None), f"{name} frame {i}: Computed presence"
        if Pa is not None:
            assert np.allclose(Pa, Pb, atol=1e-9, rtol=0), \
                f"{name} frame {i}: Computed keypoints differ"
        assert (da.get("Temporal_outliers_2D") or []) == \
            (db.get("Temporal_outliers_2D") or []), \
            f"{name} frame {i}: temporal flags differ"
        fa, fb = da.get("Filtered"), db.get("Filtered")
        assert (fa is None) == (fb is None), f"{name} frame {i}: Filtered presence"
        if fa is not None:
            assert np.allclose(fa["xyz"], fb["xyz"], atol=1e-6, rtol=0), \
                f"{name} frame {i}: Filtered xyz differ"


def test_run_online_counts():
    docs = _scenario(n=16)
    counts = op.run_online(docs, algo_params=ALGO)
    assert counts["solved"] == 16 and counts["failed"] == 0
    assert counts["filtered"] + counts["predicted"] == \
        sum(1 for d in docs if d.get("Filtered") is not None)


def test_online_is_causal_prefix_stable():
    # A live tracker: frame i's result must not change when later frames are
    # appended. Running the first m frames alone must match the first m of a
    # longer run (same Computed and Filtered).
    full = _scenario(n=20)
    short = copy.deepcopy(full)[:12]
    op.run_online(full, algo_params=ALGO)
    op.run_online(short, algo_params=ALGO)
    for i, (df, ds) in enumerate(zip(full[:12], short)):
        assert np.allclose(ff._points(df), ff._points(ds), atol=1e-9, rtol=0), \
            f"frame {i}: Computed not prefix-stable"
        ff_, fs = df.get("Filtered"), ds.get("Filtered")
        assert (ff_ is None) == (fs is None)
        if ff_ is not None:
            assert np.allclose(ff_["xyz"], fs["xyz"], atol=1e-9, rtol=0)
            assert np.allclose(ff_["coords_3d"]["P1_tail"],
                               fs["coords_3d"]["P1_tail"], atol=1e-9, rtol=0)


# ── causal temporal outlier detection + drop ──────────────────────────────────

def test_online_temporal_outlier_detection_and_drop():
    from online_pipeline import OnlineTracker
    docs = _scenario(n=20, sigma_px=1.0)
    g = docs[10]["Coordinates_2D"]["p2_nose"]["GT"]        # gross outlier at frame 10
    docs[10]["Coordinates_2D"]["p2_nose"]["Noisy_GT"] = aio.vec2(
        np.array([g["u"], g["v"]]) + np.array([40.0, 0.0]))
    ap = dict(ALGO, temporal_outliers=True, sigma_px=1.0, temporal_outlier_sigma=6.0)
    OnlineTracker(algo_params=ap).run(docs)
    assert docs[10]["Temporal_outliers_2D"] == ["p2_nose"]
    assert all(docs[i].get("Temporal_outliers_2D") == [] for i in range(20) if i != 10)
    # the flagged keypoint was dropped from that frame's solve (dof falls to 0)
    assert docs[10]["Rejection"]["dof"] == 0


def test_online_temporal_outliers_off_by_default():
    from online_pipeline import OnlineTracker
    docs = _scenario(n=6)
    OnlineTracker(algo_params=ALGO).run(docs)
    # Detection off: no keypoint is flagged. The field is written (empty) so a
    # re-run with detection off clears any flags left by an earlier on-run.
    assert all(d.get("Temporal_outliers_2D") == [] for d in docs)


def test_online_run_with_detection_off_clears_stale_flags():
    """A detection-off run must overwrite flags from a prior detection-on run,
    otherwise the solver keeps dropping those keypoints (the two runs look the
    same). See the GUI 'with/without multiframe' identical-report bug."""
    from online_pipeline import OnlineTracker
    docs = _scenario(n=6)
    for d in docs:                              # simulate stale flags on the docs
        d["Temporal_outliers_2D"] = ["p1_tail"]
    OnlineTracker(algo_params=ALGO).run(docs)   # ALGO has temporal_outliers off
    assert all(d["Temporal_outliers_2D"] == [] for d in docs)
