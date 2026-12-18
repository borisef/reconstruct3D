"""Causal 2D temporal outlier detector (temporal_outliers.py)."""
import numpy as np

import aircraft_io as aio
from temporal_outliers import CausalKeypoint2DOutlierDetector, detect_in_docs


def _smooth_track(n=30):
    """Four keypoints drifting smoothly (a moving, slightly rotating cross)."""
    base = np.array([[-50.0, 0.0], [50.0, 0.0], [0.0, -40.0], [0.0, 40.0]])
    frames = []
    for i in range(n):
        shift = np.array([2.0 * i, 1.0 * i])          # common camera drift
        frames.append(base + shift + 0.3 * i * np.array([[0, 1], [0, -1], [1, 0], [-1, 0]]))
    return frames


def test_flags_a_single_jump():
    det = CausalKeypoint2DOutlierDetector(sigma_px=1.0, threshold_sigma=6.0)
    frames = _smooth_track()
    flags = [det.update(i, f) for i, f in enumerate(frames[:10])]
    assert not any(m.any() for m in flags)            # smooth track: nothing flagged
    # inject a 40 px jump on keypoint 2 at frame 10
    bad = frames[10].copy(); bad[2] += np.array([40.0, 0.0])
    m = det.update(10, bad)
    assert m[2] and m.sum() == 1                       # exactly that keypoint


def test_common_motion_not_flagged():
    # A big SHARED shift (camera re-point) moves all four points; the centroid
    # cancels it, so none is an outlier.
    det = CausalKeypoint2DOutlierDetector(sigma_px=1.0, threshold_sigma=6.0)
    frames = _smooth_track()
    for i, f in enumerate(frames[:5]):
        det.update(i, f)
    jumped = frames[5] + np.array([200.0, -150.0])     # whole image jumps
    assert not det.update(5, jumped).any()


def test_outlier_does_not_poison_next_frame():
    det = CausalKeypoint2DOutlierDetector(sigma_px=1.0, threshold_sigma=6.0)
    frames = _smooth_track()
    for i, f in enumerate(frames[:8]):
        det.update(i, f)
    bad = frames[8].copy(); bad[1] += np.array([50.0, 0.0])
    assert det.update(8, bad)[1]
    assert not det.update(9, frames[9]).any()          # clean frame after: no flag


def test_missing_points_tolerated():
    det = CausalKeypoint2DOutlierDetector(sigma_px=1.0, threshold_sigma=6.0)
    f = _smooth_track()[0]
    f2 = [None, f[1], f[2], f[3]]
    m = det.update(0, f2)
    assert m.shape == (4,) and not m.any()


def test_detect_in_docs_sets_field_and_names():
    frames = _smooth_track(12)
    frames[6][0] += np.array([45.0, 0.0])              # tail jumps at frame 6
    docs = []
    for f in frames:
        c2 = {name: {"Noisy_GT": {"u": f[i][0], "v": f[i][1]}}
              for i, name in enumerate(aio.KEYPOINTS_2D)}
        docs.append({"Coordinates_2D": c2})
    flagged = detect_in_docs(docs, sigma_px=1.0, threshold_sigma=6.0)
    assert flagged[6] == ["p1_tail"]
    assert docs[6]["Temporal_outliers_2D"] == ["p1_tail"]
    assert all(docs[i]["Temporal_outliers_2D"] == [] for i in range(len(docs)) if i != 6)
