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


def _noisy_docs(n=60, sigma=3.0, outlier_frame=40, outlier_kp=2, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    base = np.array([[-50.0, 0.0], [50.0, 0.0], [0.0, -40.0], [0.0, 40.0]])
    docs = []
    for i in range(n):
        f = base + np.array([2.0 * i, 1.0 * i]) + rng.normal(0.0, sigma, size=(4, 2))
        if i == outlier_frame:
            f[outlier_kp] += np.array([40.0, 0.0])
        c2 = {name: {"Noisy_GT": {"u": f[j][0], "v": f[j][1]}}
              for j, name in enumerate(aio.KEYPOINTS_2D)}
        docs.append({"Coordinates_2D": c2})
    return docs


def test_adaptive_threshold_is_independent_of_sigma_px():
    import copy
    docs = _noisy_docs()
    f_small = detect_in_docs(copy.deepcopy(docs), sigma_px=1.0, threshold_sigma=6.0)
    f_big = detect_in_docs(copy.deepcopy(docs), sigma_px=50.0, threshold_sigma=6.0)
    # past warm-up the scale is data-driven, so the flags match for any sigma_px
    assert f_small[25:] == f_big[25:]
    assert f_small[40] == ["p3_left_wing"]


def test_no_false_flags_on_real_noise_with_tiny_sigma_px():
    # The reported bug: a too-small sigma_px used to flag normal scatter. The
    # adaptive scale must not, even at sigma_px far below the true 3 px noise.
    docs = _noisy_docs(outlier_frame=-1)        # no injected outlier
    flagged = detect_in_docs(docs, sigma_px=1.0, threshold_sigma=6.0)
    assert all(f == [] for f in flagged[25:])   # past warm-up: no false flags
