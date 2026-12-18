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


def _run_batch(docs, fp):
    for d in docs:
        algo.solve_document(d, params=ALGO)
    ff.fix_flips(docs, params=dict(ff.FLIP_PARAMS))
    rr.refit_scenario(docs, params={"history_frames": fp["refit_history_frames"]})
    tf.filter_scenario(docs, fp)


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
    assert all("Temporal_outliers_2D" not in d for d in docs)
