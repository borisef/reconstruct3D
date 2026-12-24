"""Prototype-based matching: classify each solved frame against known aircraft.

Every solved frame yields a reconstructed geometry with two sizes -- body length
``L1`` and wing span ``L2`` -- plus ``alpha``, the wings' crossing point along the
body (0 = tail .. 1 = nose; see ``flip_fix._shape``). This module compares that
geometry against a set of known *prototypes* (each a reference ``L1 / L2 / alpha``)
and, over a sliding window of frames, declares the best match per frame -- or
``UNKNOWN`` when nothing fits well.

Distance metric (per frame, per prototype): the result is mapped into a 2-D frame
with its nose at ``(0, 1)`` and tail at ``(0, -1)`` (body length -> 2), wings in
proportion; each prototype is mapped the same way and Procrustes-fitted onto the
result, and the error is the mean residual distance / ``max(2, wing_span) / 2`` of
the result (half the larger dimension, L/2). Two modes:

- ``ignore_scale``: each prototype is normalized to its own body length and the
  fit may rescale it -- only the shape (aspect ratio + alpha) matters.
- ``regular``: every prototype is mapped with the *result's* scale factor and
  nose anchor, then fitted with a scale-fixed transform -- so a size difference
  leaves a residual (size counts).

The error is mapped to a similarity score in ``[0, 1]`` via
``score = 1 - min(err / tau, 1)`` (1 = perfect match; 0 once the error reaches
``tau``; with the default ``tau = 1`` this is ``1 - min(err, 1)``). Per-frame
scores are then aggregated over a centered sliding window, by one of:

- ``median``: median of the prototype's per-frame scores in the window.
- ``kmax``: mean of the prototype's top-``k`` per-frame scores in the window.
- ``voting``: each frame votes for its single best class (per-frame argmax); the
  value is win-count / number-of-voting-frames -- the ratio of being best.
- ``kvoting``: same per-frame vote, but win-count / ``k`` (clamped to 1), so a
  class reaches 1.0 once it wins ``k`` times. With ``k == window`` it equals
  ``voting``.

For ``median`` / ``kmax`` the ``UNKNOWN`` class is a flat decision floor at
``unknown_threshold``. For ``voting`` / ``kvoting`` UNKNOWN instead competes
per-frame as a constant class at that threshold, so its aggregated value is the
*ratio of frames it won* (e.g. 80% UNKNOWN -> 0.8). Either way the per-frame label
is whichever class (prototypes together with UNKNOWN) sits highest.

The module is GUI-free and depends only on numpy, so it is easy to unit-test.
"""

import numpy as np


# Error->score scales (tau) live here rather than in the GUI dialog so they stay
# easy to tune without crowding the upper row of controls.
DEFAULTS = {
    "error_mode": "ignore_scale",  # "ignore_scale" | "regular"
    "window": 7,                  # sliding-window size in frames (odd -> centered)
    "aggregation": "median",      # "median" | "kmax" | "voting" | "kvoting"
    "k": 3,                       # K for "kmax" / "kvoting"
    "unknown_threshold": 0.9,     # flat UNKNOWN line / decision floor, in [0, 1]
    "tau_ignore_scale": 1.0,      # error at which the ignore_scale score hits 0
    "tau_regular": 1.0,           # error at which the regular score hits 0
}


def real_points(L1, L2, alpha):
    """Four 2-D keypoints in metres, nose at the origin, body pointing down -y.

    Tail at ``(0, -L1)``; the wings span ``L2`` at the crossing height
    ``y = -(1 - alpha) * L1`` (``alpha`` = 0 at the tail .. 1 at the nose).
    Returns a ``(4, 2)`` array ordered ``[tail, nose, left_wing, right_wing]``.
    """
    L1 = float(L1)
    L2 = float(L2)
    alpha = float(alpha)
    wy = -(1.0 - alpha) * L1
    return np.array([
        [0.0, -L1],        # tail
        [0.0, 0.0],        # nose
        [L2 / 2.0, wy],    # left wing
        [-L2 / 2.0, wy],   # right wing
    ], dtype=float)


def _map_points(L1, L2, alpha, f):
    """``real_points`` scaled by ``f`` with the nose anchored at ``(0, 1)``."""
    return real_points(L1, L2, alpha) * f + np.array([0.0, 1.0])


def normalized_points(L1, L2, alpha):
    """Four 2-D points with the aircraft normalized to its own body length.

    Nose at ``(0, 1)``, tail at ``(0, -1)`` (body length -> 2); wings keep the
    true proportions (tips at ``(+/-L2/L1, 2*alpha - 1)``). Example:
    ``L1 = L2 = 10, alpha = 0.5`` -> wings at ``(1, 0)`` / ``(-1, 0)``. This is
    ``_map_points`` with the aircraft's own scale ``f = 2 / L1``.
    """
    if float(L1) == 0:
        raise ValueError("L1 must be non-zero")
    return _map_points(L1, L2, alpha, 2.0 / float(L1))


def _umeyama(src, dst, allow_scale=True):
    """Similarity transform (scale ``s``, rotation ``R``, translation ``t``)
    that best maps ``src`` onto ``dst`` in the least-squares sense (Umeyama
    1991). With ``allow_scale`` the scale is free, so the fit is size-invariant."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Xs, Xd = src - mu_s, dst - mu_d
    cov = (Xd.T @ Xs) / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, d])
    R = U @ D @ Vt
    if allow_scale:
        var_s = (Xs ** 2).sum() / n
        s = float((S * np.array([1.0, d])).sum() / var_s) if var_s > 0 else 1.0
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def procrustes_fit(src, dst, allow_scale=True):
    """Fit ``src`` points to ``dst`` by a similarity transform; return the fitted
    points and the mean per-point residual distance."""
    s, R, t = _umeyama(src, dst, allow_scale)
    fitted = s * (src @ R.T) + t
    resid = float(np.mean(np.linalg.norm(dst - fitted, axis=1)))
    return fitted, resid


def fit_prototype(result, proto, mode="ignore_scale"):
    """Procrustes-fit a prototype shape onto a result shape.

    The result is always mapped with its own scale ``f = 2 / L1_result`` (nose at
    ``(0, 1)``, tail at ``(0, -1)``). The two modes differ in how the prototype is
    placed and whether the fit may rescale it:

    - ``ignore_scale``: the prototype is normalized to its *own* body length
      (``normalized_points``) and aligned with a *free-scale* similarity transform
      -- size is ignored, so only the shape (aspect ratio + alpha) matters.
    - ``regular``: the prototype is mapped with the *result's* scale ``f`` and the
      same nose anchor, then aligned with a *scale-fixed* transform (rotation +
      translation only) -- so a prototype of a different real size leaves a
      residual. E.g. an orlan with a 5 m body, when the result body is 10 m
      (``f = 0.2``), has its nose at ``(0, 1)`` and its tail at ``(0, 0)``.

    The error is the mean residual distance / (``max(2, wing_span) / 2``) of the
    result -- i.e. normalized by half the larger dimension (L/2); body length is 2.
    Returns a dict with ``result_points``, ``fitted``, ``residual`` and ``error``.
    Raises on a degenerate (zero-``L1``) result/prototype.
    """
    L1r = float(result["L1"])
    if L1r == 0:
        raise ValueError("result L1 must be non-zero")
    fr = 2.0 / L1r
    rp = _map_points(result["L1"], result["L2"], result["alpha"], fr)
    if mode == "regular":
        # Same scale factor + nose anchor as the result; keep the size difference.
        pp = _map_points(proto["L1"], proto["L2"], proto["alpha"], fr)
        allow_scale = False
    else:  # ignore_scale
        L1p = float(proto["L1"])
        if L1p == 0:
            raise ValueError("proto L1 must be non-zero")
        pp = _map_points(proto["L1"], proto["L2"], proto["alpha"], 2.0 / L1p)
        allow_scale = True
    fitted, resid = procrustes_fit(pp, rp, allow_scale)
    wing = float(np.linalg.norm(rp[2] - rp[3]))      # result wing-tip distance
    denom = max(2.0, wing) / 2.0        # half the larger dimension (L/2)
    return {"result_points": rp, "fitted": fitted, "residual": resid,
            "error": resid / denom}


def frame_error(result, proto, mode):
    """Shape error between a result and a prototype (Procrustes residual / size).

    ``ignore_scale`` -> scale-invariant shape error; ``regular`` -> scale-aware
    error (size mismatch counts). Returns ``nan`` if the result is
    missing/degenerate.
    """
    if result is None:
        return float("nan")
    try:
        return fit_prototype(result, proto, mode)["error"]
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return float("nan")


def error_to_score(err, mode, params):
    """Map an error to a similarity score in ``[0, 1]`` (1 = perfect match).

    ``score = 1 - min(err / tau, 1)``: 1 at zero error, 0 once the error reaches
    ``tau`` (and stays 0 beyond). With the default ``tau = 1`` this is exactly
    ``1 - min(err, 1)`` -- score 1 for a perfect match, 0 once the mean residual
    reaches the aircraft's size.
    """
    if not np.isfinite(err):
        return float("nan")
    tau = params["tau_regular"] if mode == "regular" \
        else params["tau_ignore_scale"]
    tau = float(tau)
    if tau <= 0:
        return float("nan")
    return float(1.0 - min(err / tau, 1.0))


def aggregate(window_scores, params):
    """Aggregate a window of per-frame scores to one value (NaN-aware).

    ``median`` -> median of the finite scores; ``kmax`` -> mean of the ``k``
    largest finite scores (an optimistic summary that ignores brief dips).
    Returns ``nan`` when the window has no finite score.
    """
    vals = np.asarray(window_scores, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    if params["aggregation"] == "kmax":
        k = max(1, int(params["k"]))
        top = np.sort(vals)[::-1][:k]
        return float(np.mean(top))
    return float(np.median(vals))


def _sliding(raw, params):
    """Centered sliding-window aggregation of a 1-D per-frame score array."""
    n = len(raw)
    w = max(1, int(params["window"]))
    half = w // 2
    out = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = aggregate(raw[lo:hi], params)
    return out


def match_sequence(results, prototypes, params=None):
    """Classify a frame sequence against the prototypes.

    ``results``: list over frames of ``{"L1","L2","alpha"}`` (or ``None`` for an
    unsolved frame). ``prototypes``: list of ``{"name","L1","L2","alpha"}`` (the
    use-enabled, non-UNKNOWN rows). Returns a dict:

    - ``frames``: ``np.arange(n)``
    - ``scores``: ``{name: np.array}`` of the windowed scores per prototype
    - ``unknown``: the flat UNKNOWN line at ``unknown_threshold``, or ``None`` when
      the UNKNOWN class is disabled (``params["use_unknown"] is False``)
    - ``labels``: per-frame best name (a prototype name, ``"UNKNOWN"``, or ``None``
      when UNKNOWN is disabled and no prototype has a finite score)
    """
    p = dict(DEFAULTS)
    if params:
        p.update(params)
    mode = p["error_mode"]
    agg = p["aggregation"]
    use_unknown = bool(p.get("use_unknown", True))
    n = len(results)
    frames = np.arange(n)
    names = [proto["name"] for proto in prototypes]

    # Per-frame raw score matrix (n frames x P prototypes).
    P = len(prototypes)
    raw = np.full((n, P), np.nan)
    for j, proto in enumerate(prototypes):
        raw[:, j] = [error_to_score(frame_error(r, proto, mode), mode, p)
                     for r in results]

    t = float(p["unknown_threshold"])
    scores = {}
    if agg in ("voting", "kvoting"):
        # Each frame votes for its single best class (the prototypes together with
        # UNKNOWN, a constant class at score ``t``). ``voting`` normalizes the
        # window win-count by the number of voting frames (the ratio of being
        # best); ``kvoting`` normalizes by ``K`` (clamped to 1), so a class reaches
        # 1.0 once it wins K times. With ``K == window`` (a full window) the two
        # coincide. UNKNOWN's value is thus the ratio of frames it won -- e.g. 80%
        # UNKNOWN -> 0.8.
        kv = max(1, int(p["k"]))
        votes = np.zeros((n, P))
        unk_votes = np.zeros(n)
        voted = np.zeros(n, dtype=bool)
        for i in range(n):
            cand = [(raw[i, j], j) for j in np.where(np.isfinite(raw[i]))[0]]
            if use_unknown:
                cand.append((t, -1))        # UNKNOWN competes as a constant class
            if not cand:
                continue
            voted[i] = True
            _s, j = max(cand, key=lambda sj: sj[0])   # single best (top-1)
            if j == -1:
                unk_votes[i] = 1.0
            else:
                votes[i, j] = 1.0
        w = max(1, int(p["window"]))
        half = w // 2

        def _frac(col_votes):
            out = np.full(n, np.nan)
            for i in range(n):
                lo, hi = max(0, i - half), min(n, i + half + 1)
                vc = int(voted[lo:hi].sum())
                if vc == 0:
                    continue
                wins = col_votes[lo:hi].sum()
                out[i] = min(wins / kv, 1.0) if agg == "kvoting" else wins / vc
            return out

        for j, name in enumerate(names):
            scores[name] = _frac(votes[:, j])
        unknown = _frac(unk_votes) if use_unknown else None
    else:
        for j, name in enumerate(names):
            scores[name] = _sliding(raw[:, j], p)
        # UNKNOWN is a flat decision floor at ``t`` for score-based aggregations.
        unknown = np.full(n, t) if use_unknown else None

    labels = []
    for i in range(n):
        best_name, best_val = None, -np.inf
        for name in names:
            v = scores[name][i]
            if np.isfinite(v) and v > best_val:
                best_name, best_val = name, v
        # UNKNOWN wins ties (so a prototype must strictly beat the floor / the
        # UNKNOWN vote-fraction to be declared).
        if unknown is not None and np.isfinite(unknown[i]) \
                and unknown[i] >= best_val:
            best_name = "UNKNOWN"
        labels.append(best_name)

    return {"frames": frames, "scores": scores, "unknown": unknown,
            "labels": labels}
