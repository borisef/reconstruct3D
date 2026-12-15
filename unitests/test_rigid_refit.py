"""Tests for the multi-frame Rigid Refit step (rigid_refit.py) and its GUI
button."""
import copy
import inspect
import json

import numpy as np
import pytest

import main as algo
import flip_fix as ff
import main_compare_filters as mcf
import rigid_refit as rr
import trajectory_filter as tf
from test_flip_fix import (TEST4, TEST4_ALGO, _add_fin, _attach_scenario,
                           _inject_flip, _reject, _rot_err, _scenario,
                           _test4_solved, viewer)  # noqa: F401


def _geom_of(d):
    L1, L2, al = ff._shape(ff._points(d))
    return {"L1": L1, "L2": L2, "alpha": al}


# --------------------------------------------------------------------------- #
# the step
# --------------------------------------------------------------------------- #
def _scale_wing(d, s):
    """Scale a frame's solved span by ``s`` about the wing midpoint."""
    P = ff._points(d).copy()
    mid = 0.5 * (P[2] + P[3])
    P[2], P[3] = mid + s * (P[2] - mid), mid + s * (P[3] - mid)
    algo.store_computed(d, P)


def _set_usable(d, key, flag):
    d["Rejection"] = dict(d["Rejection"],
                          usable=dict(d["Rejection"]["usable"], **{key: flag}))


def _brute_geometry(docs, N, K):
    """``rr.causal_geometry`` re-derived with np.median over explicit windows."""
    chain = set(ff.chain_indices(docs))
    k_min = min(K, N) if N else K
    held = {k: [None, None] for k in rr.GEOM_KEYS}
    out = []
    for i in range(len(docs)):
        lo = max(0, i - N + 1) if N else 0
        g = {}
        for j, k in enumerate(rr.GEOM_KEYS):
            win = [w for w in range(lo, i + 1) if w in chain]
            a = [ff._shape(ff.solved_points(docs[w]))[j] for w in win]
            u = [ff._shape(ff.solved_points(docs[w]))[j] for w in win
                 if ff.solved_rejection(docs[w])["usable"].get(k, True)]
            if len(u) >= k_min:
                held[k][0] = float(np.median(u))
            if a:
                held[k][1] = float(np.median(a))
            g[k] = held[k][0] if held[k][0] is not None else held[k][1]
        out.append(None if None in g.values() else g)
    return out


def test_refit_scenario_holds_the_causal_geometry():
    docs = _scenario(60, (20, 40), n=12)
    before = [ff._points(d).copy() for d in docs]
    G = rr.causal_geometry(docs)
    assert len({g["L2"] for g in G}) > 1          # it evolves frame by frame
    res = rr.refit_scenario(docs)
    assert res["n_refit"] == 12 and res["n_failed"] == 0
    assert res["n_no_geometry"] == 0 and res["no_geometry_idx"] == []
    assert res["n_rejected"] == 0 and res["unrejected_idx"] == []
    assert res["geometry"] == pytest.approx(G[-1])
    assert res["params"] == rr.REFIT_PARAMS
    assert res["rot_change_deg"]["max"] < 5.0
    for d, P, g in zip(docs, before, G):
        assert _geom_of(d) == pytest.approx(g, rel=1e-6, abs=1e-6)
        b = d["Rigid_refit"]
        assert np.array_equal(np.asarray(b["prev_P"]), P)
        assert b["rejected"] is False and b["unrejected"] is False
        assert b["geometry"] == pytest.approx(g)
        assert _rot_err(d) < 5.0
        # the Computed 2D / Results follow the refit pose
        assert d["Results"] is not None
    json.dumps([d["Rigid_refit"] for d in docs])
    # a given geometry (e.g. a known aircraft) for every frame
    geom = {"L1": 30.5, "L2": 39.5, "alpha": 0.48}
    rr.refit_scenario(docs, geometry=geom)
    for d in docs:
        assert _geom_of(d) == pytest.approx(geom, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("N,K", [(0, 10), (0, 1), (3, 10), (5, 2), (1, 1)])
def test_causal_geometry_matches_windowed_median(N, K):
    docs = _scenario(60, (20, 40), n=16)
    _reject(docs[4], ["BOUND_ACTIVE"])            # not a size source
    for i in (2, 7, 8, 9, 13):
        _set_usable(docs[i], "L2", False)
    _set_usable(docs[11], "alpha", False)
    G = rr.causal_geometry(docs, N, K)
    for g, ref in zip(G, _brute_geometry(docs, N, K)):
        assert g == pytest.approx(ref, rel=1e-12, abs=1e-12)


def test_causal_geometry_ignores_future_frames():
    docs = _scenario(60, (20, 40), n=16)
    G = rr.causal_geometry(docs, 0, 1)
    for d in docs[8:]:
        _scale_wing(d, 1.5)
    G2 = rr.causal_geometry(docs, 0, 1)
    assert G2[:8] == G[:8]
    assert G2[-1]["L2"] > G[-1]["L2"] * 1.2
    # ... and neither does the refit
    a, b = _scenario(60, (20, 40), n=16), _scenario(60, (20, 40), n=16)
    for d in b[8:]:
        _scale_wing(d, 1.5)
    rr.refit_scenario(a)
    rr.refit_scenario(b)
    for da, db in zip(a[:8], b[:8]):
        assert np.array_equal(ff._points(da), ff._points(db))


def test_history_window_forgets_early_frames():
    docs = _scenario(60, (20, 40), n=16)
    true_l2 = ff._shape(ff._points(docs[0], "GT"))[1]
    for d in docs[:10]:
        _scale_wing(d, 1.5)
    all_hist = rr.causal_geometry(docs, 0, 1)
    short = rr.causal_geometry(docs, 3, 1)
    assert all_hist[-1]["L2"] > 1.3 * true_l2
    assert short[-1]["L2"] == pytest.approx(true_l2, rel=0.05)
    res = rr.refit_scenario(docs, params={"history_frames": 3,
                                          "min_usable": 1})
    assert res["params"]["history_frames"] == 3
    assert _geom_of(docs[-1])["L2"] == pytest.approx(short[-1]["L2"])


def test_causal_geometry_holds_when_the_window_has_no_usable_value():
    docs = _scenario(60, (20, 40), n=16)
    for d in docs[8:]:
        _set_usable(d, "L2", False)
    G = rr.causal_geometry(docs, 4, 2)
    # frame 9's window 6..9 still holds 2 usable spans; from frame 10 on
    # fewer than 2 -> its estimate is held, while L1 keeps following
    assert all(g["L2"] == G[9]["L2"] for g in G[10:])
    assert len({g["L1"] for g in G[10:]}) > 1


def test_a_lone_usable_outlier_does_not_override_the_all_values_median():
    # TEST4: no usable span for 486 frames, then a 24 m one (true 20 m)
    docs = _scenario(60, (20, 40), n=16)
    for d in docs:
        _set_usable(d, "L2", False)
    _scale_wing(docs[10], 1.4)
    _set_usable(docs[10], "L2", True)
    lone = ff._shape(ff._points(docs[10]))[1]
    G = rr.causal_geometry(docs, 0, 10)
    allv = [float(np.median([ff._shape(ff._points(d))[1]
                             for d in docs[:i + 1]])) for i in range(16)]
    assert [g["L2"] for g in G] == pytest.approx(allv)
    assert G[10]["L2"] < 0.9 * lone
    assert rr.causal_geometry(docs, 0, 1)[10]["L2"] == pytest.approx(lone)


def test_refit_without_accepted_frames_needs_a_geometry():
    docs = _scenario(60, (20, 40), n=6)
    for d in docs:
        _reject(d, ["BOUND_ACTIVE"])
    before = [ff._points(d).copy() for d in docs]
    res = rr.refit_scenario(docs)
    assert res["n_refit"] == 0 and res["geometry"] is None
    assert res["n_no_geometry"] == 6 and res["no_geometry_idx"] == list(range(6))
    for d, P in zip(docs, before):
        assert np.array_equal(ff._points(d), P) and d["Rigid_refit"] is None
    res = rr.refit_scenario(docs, geometry={"L1": 30.0, "L2": 40.0,
                                            "alpha": 0.5})
    assert res["n_refit"] == 6 and res["n_no_geometry"] == 0


def test_history_parameters_are_validated():
    with pytest.raises(ValueError):
        rr.causal_geometry([], -1)
    assert tf.DEFAULT_FILTER_PARAMS["refit_history_frames"] == 0
    assert tf.filter_params({"refit_history_frames": "25"})[
        "refit_history_frames"] == 25
    with pytest.raises(ValueError):
        tf.filter_params({"refit_history_frames": -1})


def test_refit_is_idempotent_and_undoable():
    docs = _scenario(60, (20, 40), n=12)
    before = [ff._points(d).copy() for d in docs]
    rej = copy.deepcopy([d["Rejection"] for d in docs])
    rr.refit_scenario(docs)
    after = [ff._points(d).copy() for d in docs]
    rr.refit_scenario(docs)
    for d, P in zip(docs, after):
        assert np.allclose(ff._points(d), P, atol=1e-9)
        assert np.array_equal(np.asarray(d["Rigid_refit"]["prev_P"]),
                              before[docs.index(d)])
    assert rr.undo_scenario(docs) == 12
    for d, P, r in zip(docs, before, rej):
        assert np.array_equal(ff._points(d), P)
        assert d["Rigid_refit"] is None and d["Rejection"] == r
    assert rr.undo_scenario(docs) == 0


def test_resolve_clears_rigid_refit():
    docs = _scenario(60, (20, 40), n=6)
    rr.refit_scenario(docs)
    algo.solve_document(docs[2])
    assert docs[2]["Rigid_refit"] is None


def test_geometry_override_and_empty_scenario():
    assert rr.refit_scenario([])["n_refit"] == 0
    docs = _scenario(60, (20, 40), n=4)
    g = {"L1": 31.0, "L2": 41.0, "alpha": 0.5}
    res = rr.refit_scenario(docs, geometry=g)
    assert res["geometry"] == g
    for d in docs:
        assert _geom_of(d) == pytest.approx(g, rel=1e-6)


def test_fix_flip_after_refit_equals_fix_flip_alone():
    a = _add_fin(_scenario(60, (20, 40), n=16))
    _inject_flip(a[5])
    b = copy.deepcopy(a)
    ra = ff.fix_flips(a)
    flipped = _rot_err(b[5])
    c = copy.deepcopy(b)
    for d in c:
        del d["Tail_top_2D"]
    rr.refit_scenario(c)
    # without a fin the refit is local: it keeps the flipped frame flipped
    assert flipped > 90 and _rot_err(c[5]) > 90
    assert c[5]["Rigid_refit"]["branch"] == "refit"
    # with one, the frame's fin turns the refit to the right branch
    res = rr.refit_scenario(b)
    assert res["fin_switched_idx"] == [5] and _rot_err(b[5]) < 5.0
    assert b[5]["Rigid_refit"]["branch"] == "mirror"
    rb = ff.fix_flips(b)                 # undoes the refit first
    assert rb["switched_idx"] == ra["switched_idx"] == [5]
    for da, db in zip(a, b):
        assert np.allclose(ff._points(da), ff._points(db))
        assert db["Rigid_refit"] is None
        assert db["Rejection"] == da["Rejection"]
    # ... and a refit after Fix Flip keeps the corrected branch
    rr.refit_scenario(b)
    assert _rot_err(b[5]) < 5.0


def test_refit_unrejects_a_frame_rejected_for_its_free_size():
    docs = _scenario(60, (20, 40), n=12)
    _reject(docs[5], ["BOUND_ACTIVE", "L2_RANGE_NOT_MET"])
    solved_rej = copy.deepcopy(docs[5]["Rejection"])
    res = rr.refit_scenario(docs)
    assert res["n_rejected"] == 1 and res["unrejected_idx"] == [5]
    assert res["n_unrejected"] == 1
    r = docs[5]["Rejection"]
    assert r["reject"] is False and r["hard_reasons"] == []
    assert r["reasons"] == r["soft_reasons"] == ["ROLL_UNOBSERVABLE"]
    assert r["rigid_refit_cleared"] == ["BOUND_ACTIVE", "L2_RANGE_NOT_MET"]
    assert "flip_fix_cleared" not in r
    assert r["usable"] == {"L1": False, "L2": False, "alpha": False,
                           "rotation": False, "position": True}
    b = docs[5]["Rigid_refit"]
    assert b["rejected"] is True and b["unrejected"] is True
    assert b["prev_rejection"] == solved_rej
    chk = b["unreject"]
    assert chk["curable"] and chk["geometry_ok"] and chk["axis_dot"] > 0
    assert chk["chi2"] <= chk["chi2_threshold"]
    assert tf._measured_stats(docs[5]) is not None     # the filter uses it
    # idempotent: the re-run starts from the solver's verdict again
    res2 = rr.refit_scenario(docs)
    assert res2["unrejected_idx"] == [5] and docs[5]["Rejection"] == r
    # unreject off: refit pose, rejection kept
    res3 = rr.refit_scenario(docs, params={"unreject": False})
    assert res3["unrejected_idx"] == [] and res3["n_rejected"] == 1
    assert docs[5]["Rejection"] == solved_rej
    assert docs[5]["Rigid_refit"]["unreject"]["curable"] is True
    # undo restores the verdict
    rr.refit_scenario(docs)
    rr.undo_refit(docs[5])
    assert docs[5]["Rejection"] == solved_rej


@pytest.mark.parametrize("hard", [["ILL_CONDITIONED"],
                                  ["BOUND_ACTIVE", "SOLVER_FAILED"], []])
def test_refit_keeps_rejections_it_does_not_cure(hard):
    docs = _scenario(60, (20, 40), n=8)
    _reject(docs[3], hard)
    res = rr.refit_scenario(docs)
    assert res["n_rejected"] == 1 and res["unrejected_idx"] == []
    assert docs[3]["Rejection"]["reject"] is True
    assert docs[3]["Rigid_refit"]["unreject"]["curable"] is False
    assert docs[3]["Rigid_refit"]["unrejected"] is False


def test_refit_keeps_rejection_when_the_geometry_is_out_of_bounds():
    docs = _scenario(60, (20, 40), n=8)
    _reject(docs[3], ["BOUND_ACTIVE"])
    docs[3]["Algorithm_parameters"] = dict(
        docs[3]["Algorithm_parameters"], L2_min=1.0, L2_max=20.0)
    res = rr.refit_scenario(docs)
    assert res["unrejected_idx"] == []
    assert docs[3]["Rigid_refit"]["unreject"]["geometry_ok"] is False


def test_refit_after_fix_flip_unrejection_keeps_it():
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    _inject_flip(docs[5])
    _reject(docs[5], ["FIT_INCONSISTENT"])
    ff.fix_flips(docs)
    assert docs[5]["Flip_fix"]["unrejected"] is True
    r = copy.deepcopy(docs[5]["Rejection"])
    rr.refit_scenario(docs)
    assert docs[5]["Rejection"] == r                    # accepted, unchanged
    assert docs[5]["Rigid_refit"]["rejected"] is False
    assert _rot_err(docs[5]) < 5.0


def test_size_rejection_fix_flip_keeps_is_cured_by_the_refit():
    # A flipped frame rejected for its size: Fix Flip corrects the branch but
    # (keeping the frame's own size) leaves it rejected; Rigid Refit, with
    # the causal size, accepts it.
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    _inject_flip(docs[5])
    _reject(docs[5], ["BOUND_ACTIVE", "L2_RANGE_NOT_MET"])
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == [5] and res["unrejected_idx"] == []
    assert docs[5]["Rejection"]["reject"] is True
    assert _rot_err(docs[5]) < 5.0
    res = rr.refit_scenario(docs)
    assert res["unrejected_idx"] == [5]
    r = docs[5]["Rejection"]
    assert r["reject"] is False
    assert r["rigid_refit_cleared"] == ["BOUND_ACTIVE", "L2_RANGE_NOT_MET"]
    assert docs[5]["Flip_fix"]["switched"] is True
    assert _rot_err(docs[5]) < 5.0


def test_refit_fixes_test4_knife_edge_frame(viewer):
    # TEST4 frame 4902 (index 4901) of the reported run (3.375 px 2D, 3 deg
    # velocity noise, seed 0): knife-edge, the free solve shrinks the span to
    # 3.6 m and rolls 79 deg off -- yet is accepted. With the scenario's
    # size held fixed the pose is right.
    d = _test4_solved(viewer, 4901)
    assert d["Rejection"]["reject"] is False
    assert "L2_UNOBSERVABLE" in d["Rejection"]["soft_reasons"]
    assert _rot_err(d) > 60 and _geom_of(d)["L2"] < 6
    res = rr.refit_scenario([d], geometry={"L1": 10.0, "L2": 20.0,
                                           "alpha": 0.1})
    assert res["n_refit"] == 1 and res["n_changed_10deg"] == 1
    assert _rot_err(d) < 2.0


@pytest.mark.parametrize("i,branch", [(4900, "mirror"), (4903, "mirror"),
                                      (4901, "refit")])
def test_refit_fin_picks_the_branch_fix_flip_could_not(viewer, i, branch):
    # TEST4 frames 4901 / 4904 (1-based) of the same run: knife-edge, solved
    # with a ~3.4 m span on the side the fin contradicts. With that own size
    # FixFlip has no distinct mirror (fin conflict, without its free-span fin
    # fit); with the rigid size the refit's mirror exists and the frame's fin
    # picks it. Frame 4902's fin agrees with the local refit.
    d = _test4_solved(viewer, i)
    assert d["Rejection"]["reject"] is False and _rot_err(d) > 60
    assert _geom_of(d)["L2"] < 4
    res = ff.fix_flips([d], params={"fin_fit": False})
    assert res["switched_idx"] == [] and res["fin_fit_idx"] == []
    if branch != "refit":
        assert res["fin_conflict_idx"] == [0]
    geom = {"L1": 10.0, "L2": 20.0, "alpha": 0.1}
    # without the fin the local refit lands on the inverted branch
    nofin = copy.deepcopy(d)
    del nofin["Tail_top_2D"]
    rr.refit_scenario([nofin], geometry=geom)
    assert nofin["Rigid_refit"]["branch"] == "refit"
    assert (_rot_err(nofin) > 150) is (branch != "refit")
    res = rr.refit_scenario([d], geometry=geom)
    b = d["Rigid_refit"]
    assert b["branch"] == branch and set(b["fin_cos"]) >= {"refit"}
    assert res["fin_switched_idx"] == ([] if branch == "refit" else [0])
    assert _rot_err(d) < 3.0


@pytest.mark.parametrize("i", [4900, 4903])
def test_refit_after_the_fin_fit_finds_the_rigid_pose(viewer, i):
    # The same frames with Fix Flip's default free-span fin fit: it already
    # puts the fin up (L2 ~ 5 m, still ~30 deg off); the rigid size then
    # gives the right roll by the local refit alone.
    d = _test4_solved(viewer, i)
    assert ff.fix_flips([d])["fin_fit_idx"] == [0]
    res = rr.refit_scenario([d], geometry={"L1": 10.0, "L2": 20.0,
                                           "alpha": 0.1})
    assert res["fin_switched_idx"] == []
    assert d["Rigid_refit"]["branch"] == "refit"
    assert _rot_err(d) < 3.0


def test_compare_filters_rigid_refit_flag():
    for k in ("rigid_refit", "refit_history"):
        assert k in inspect.signature(mcf.run).parameters
    rng = np.random.default_rng(0)
    frames = mcf.synthetic_trajectory(rng, 12)
    docs, dropped = mcf.build_scenario_docs(
        mcf._camera(), frames, 0.5, 0.5, 0.0, 0.0, rng, "joint constrained",
        rigid_refit=True, refit_history=3)
    kept = [i for i in range(len(docs)) if i not in dropped]
    assert kept and all(docs[i].get("Rigid_refit") for i in kept)
    solved = copy.deepcopy(docs)
    rr.undo_scenario(solved)
    G = rr.causal_geometry(solved, 3, rr.REFIT_PARAMS["min_usable"])
    assert all(docs[i]["Rigid_refit"]["geometry"] == G[i] for i in kept)


# --------------------------------------------------------------------------- #
# GUI: the Rigid Refit button
# --------------------------------------------------------------------------- #
def test_viewer_rigid_refit_requires_solved_scenario(viewer, monkeypatch):
    shown = []
    monkeypatch.setattr(viewer, "_show_info", lambda t, m: shown.append(t))
    viewer._on_rigid_refit(None)
    assert shown == ["Rigid Refit"]


def test_viewer_rigid_refit_status_output_and_filtering(viewer):
    docs = _scenario(60, (20, 40), n=16)
    _reject(docs[5], ["BOUND_ACTIVE", "L2_RANGE_NOT_MET"])
    _attach_scenario(viewer, docs)
    viewer._on_filter_all(None)
    assert viewer._scenario["filtered"] is True
    viewer._frame_idx = 5
    viewer.doc = docs[5]
    viewer.filter_params = tf.filter_params({"refit_history_frames": 6})
    G = rr.causal_geometry(docs, 6, rr.REFIT_PARAMS["min_usable"])
    viewer._on_rigid_refit(None)
    assert viewer._scenario["filtered"] is False
    assert all(d.get("Filtered") is None for d in docs)
    txt = viewer._status.get_text()
    assert ("rigid refit (history 6 frames): 16 frames (1 rejected, "
            "1 of them now accepted)") in txt
    assert "final geometry L1" in txt and "fin's branch" not in txt
    banner = viewer._reject_banner.get_text()
    assert banner.startswith("accepted") and \
        "RIGID REFIT (was rejected: BOUND_ACTIVE, L2_RANGE_NOT_MET)" in banner
    assert "Cleared      BOUND_ACTIVE, L2_RANGE_NOT_MET (rigid refit)" in \
        viewer._rejection_lines(docs[5]["Rejection"])
    out = viewer._build_scenario_output()
    json.dumps(out)
    rb = out["rigid_refit"]
    assert rb["refit_ids"] == list(range(16)) and rb["unrejected_ids"] == [5]
    assert rb["fin_switched_ids"] == []             # no fin in this scenario
    assert rb["frames"][5]["branch"] == "refit"
    assert rb["frames"][5]["fin_cos"] is None
    assert rb["params"] == dict(rr.REFIT_PARAMS, history_frames=6)
    assert rb["final_geometry"] == pytest.approx(G[-1])
    assert all(f["geometry"] == pytest.approx(g)
               for f, g in zip(rb["frames"], G))
    assert rb["frames"][5]["prev_rejection"]["reject"] is True
    assert "prev_P" not in rb["frames"][5]
    p = rb["pre_refit_coord_wrt_camera"][5]
    pp = docs[5]["Rigid_refit"]["prev_P"]
    assert p["id"] == 5 and p["nose"] == pytest.approx(
        [pp[1][0], -pp[1][1], pp[1][2]])
    assert out["computed_rejection"][5]["reject"] is False
    # Filter All runs on the refit poses afterwards
    viewer._on_filter_all(None)
    assert viewer._scenario["filtered"] is True
    # Fix Flip undoes the refit and says so
    viewer._on_fix_flip(None)
    assert all(d.get("Rigid_refit") is None for d in docs)
    assert "rigid refit undone" in viewer._status.get_text()
    assert "rigid_refit" not in viewer._build_scenario_output()
    assert docs[5]["Rejection"]["reject"] is True


def test_viewer_accepted_refit_frame_banner(viewer):
    docs = _scenario(60, (20, 40), n=6)
    _attach_scenario(viewer, docs)
    viewer.filter_params = tf.filter_params()
    viewer._on_rigid_refit(None)
    assert "history all frames" in viewer._status.get_text()
    banner = viewer._reject_banner.get_text()
    assert banner.startswith("accepted") and banner.endswith("RIGID REFIT")
