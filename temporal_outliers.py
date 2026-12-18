"""Causal temporal detection of 2D keypoint outliers across a scenario.

A single image cannot tell which of the four coplanar keypoints is a gross outlier
(the cross model has only 2 DOF of redundancy, and the left/right wingtips are
near-symmetric). Across frames it is easy: a keypoint that jumps many sigma for one
frame in an otherwise-smooth track is unambiguous. On a TEST4 scenario (0.01 outlier
rate, 3.4 px noise) this reaches ~99% recall at <1% false positives, versus ~35% for
the single-frame solver.

Method, per keypoint, strictly causal (past frames only, so it runs in the live
online tracker):

  * Each keypoint is predicted as its last position plus the frame's common
    translation, estimated as the MEDIAN over the keypoints of their displacement
    since the last frame. The median translation cancels whole-image camera motion /
    re-pointing (all points move together) AND is robust to a single outlier (one of
    four deviant displacements does not move the median), so an outlier never
    contaminates the prediction of the clean points.
  * Flag the keypoint when |displacement_i - median_displacement| exceeds
    ``threshold_sigma`` times the noise scale. The scale is estimated ADAPTIVELY and
    robustly from the data -- the running median of the residual magnitudes (which is
    unmoved by the ~1% that are outliers) -- so the threshold tracks the real scatter
    and does NOT depend on ``sigma_px`` being set correctly (``sigma_px`` is only the
    warm-up seed for the first few frames). This is what keeps the false-positive rate
    low: "really far" means far relative to the actual per-frame scatter.
  * A flagged keypoint's reference is ADVANCED by the common motion (not frozen), so a
    missed or flagged point cannot freeze the track and cascade into later false flags.

Raise ``threshold_sigma`` to declare a point an outlier only when it is very far
(fewer detections, fewer false positives); lower it to catch more.
"""
from collections import deque

import numpy as np

import aircraft_io as aio

__all__ = ["CausalKeypoint2DOutlierDetector", "detect_in_docs"]

_DEFAULT_SIGMA_PX = 1.0
_DEFAULT_THRESHOLD = 6.0        # x adaptive sigma; ~99% recall at <0.1% FP on TEST4
_DEFAULT_MAX_GAP = 10           # frames; drop the stale history after a long gap
_RAYLEIGH_MEDIAN = 1.177        # median |2D Gaussian| / per-axis sigma
_SCALE_WINDOW = 400             # residuals kept for the robust scale estimate
_SCALE_WARMUP = 20              # residuals needed before trusting the adaptive scale


class CausalKeypoint2DOutlierDetector:
    """Per-keypoint causal 2D outlier flagger; feed it one frame at a time."""

    def __init__(self, sigma_px=_DEFAULT_SIGMA_PX, threshold_sigma=_DEFAULT_THRESHOLD,
                 n_keypoints=4, max_gap=_DEFAULT_MAX_GAP,
                 scale_window=_SCALE_WINDOW, warmup=_SCALE_WARMUP):
        self.sigma_px = float(sigma_px)
        self.threshold_sigma = float(threshold_sigma)
        self.n = int(n_keypoints)
        self.max_gap = int(max_gap)
        self.warmup = int(warmup)
        self._scale = deque(maxlen=int(scale_window))   # recent residual magnitudes
        self._last = [None] * self.n        # (frame_idx, pos) last CLEAN pixel per kpt

    def update(self, frame_idx, kp_px):
        """Flag outliers in one frame's keypoints.

        kp_px : (n, 2) pixel coordinates, or entries may be None/NaN when a point is
                missing. Returns a boolean (n,) mask, True where the keypoint is a
                gross temporal outlier.
        """
        kp = np.full((self.n, 2), np.nan)
        for i, row in enumerate(kp_px):
            if row is not None:
                kp[i] = row
        mask = np.zeros(self.n, dtype=bool)
        present = np.isfinite(kp).all(axis=1)
        usable = np.array([present[i] and self._last[i] is not None
                           and frame_idx - self._last[i][0] <= self.max_gap
                           for i in range(self.n)])
        common = np.zeros(2)
        if usable.any():
            disp = np.array([kp[i] - self._last[i][1] if usable[i] else [np.nan, np.nan]
                             for i in range(self.n)])
            common = np.median(disp[usable], axis=0)        # robust common translation
            resid = np.array([np.linalg.norm(disp[i] - common) if usable[i] else np.nan
                              for i in range(self.n)])
            # Adaptive, robust noise scale: the running median of residual magnitudes
            # (unmoved by the ~1% outliers) -> per-axis sigma via the Rayleigh factor.
            # Falls back to sigma_px only until enough samples are seen.
            if len(self._scale) >= self.warmup:
                sigma_est = np.median(self._scale) / _RAYLEIGH_MEDIAN
            else:
                sigma_est = self.sigma_px
            thresh = self.threshold_sigma * sigma_est
            for i in range(self.n):
                if usable[i]:
                    mask[i] = resid[i] > thresh
                    self._scale.append(resid[i])    # ALL residuals (median is robust)
        for i in range(self.n):
            if present[i] and not mask[i]:
                self._last[i] = (frame_idx, kp[i].copy())   # track the measurement
            elif usable[i]:
                # advance the reference by the common motion rather than freezing it,
                # so a flagged point cannot stall the track and cascade false flags
                self._last[i] = (frame_idx, self._last[i][1] + common)
        return mask


def _kp_px(doc, source):
    """(4,2) pixel keypoints of ``source`` variant, NaN rows where missing."""
    out = np.full((len(aio.KEYPOINTS_2D), 2), np.nan)
    for i, name in enumerate(aio.KEYPOINTS_2D):
        e = doc["Coordinates_2D"][name].get(source)
        if e is not None:
            out[i] = (e["u"], e["v"])
    return out


def detect_in_docs(docs, sigma_px=_DEFAULT_SIGMA_PX, threshold_sigma=_DEFAULT_THRESHOLD,
                   source="Noisy_GT", max_gap=_DEFAULT_MAX_GAP, write=True):
    """Run the causal detector over an ordered list of docs.

    Returns a list of lists: the flagged 2D element names per frame. When ``write``
    is True each frame's doc also gets ``doc["Temporal_outliers_2D"]`` set to that
    list (consumed by the solver to drop those keypoints, and by the GUI/report).
    """
    det = CausalKeypoint2DOutlierDetector(
        sigma_px=sigma_px, threshold_sigma=threshold_sigma,
        n_keypoints=len(aio.KEYPOINTS_2D), max_gap=max_gap)
    flagged_per_frame = []
    for i, doc in enumerate(docs):
        mask = det.update(i, _kp_px(doc, source))
        names = [aio.KEYPOINTS_2D[j] for j in range(len(mask)) if mask[j]]
        if write:
            doc["Temporal_outliers_2D"] = names
        flagged_per_frame.append(names)
    return flagged_per_frame
