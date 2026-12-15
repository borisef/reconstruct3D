"""Tests for the per-frame FixFlip step (flip_fix.py) and its GUI button."""
import copy
import os

import numpy as np
import pytest
import matplotlib.pyplot as plt

import aircraft_io as aio
import main as algo
import flip_fix as ff
import main_compare_filters as mcf
import reconstruction_utils as ru
import trajectory_filter as tf
from viewer import AircraftViewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "inputs", "aircraft_input.json")
TRUE_GEOM = {"L1": mcf.BODY_LEN, "L2": mcf.WING_SPAN, "alpha": 0.5}
INJECTED = (7, 8, 20)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _scenario(view_deg, roll_deg, n=30, seed=0, method="joint constrained"):
    """A solved 30-frame scenario: 30 m x 40 m aircraft at ~2 km flying along
    x, its body at ``view_deg`` to the line of sight, roll ramping over
    ``roll_deg``; 0.5 px / 0.5 deg noise, 0.1 s frames."""
    rng = np.random.default_rng(seed)
    cam = mcf._camera()
    v = np.deg2rad(view_deg)
    vel = np.array([np.sin(v), 0.0, np.cos(v)])
    docs = []
    for i in range(n):
        c = np.array([-30.0 + 2.0 * i, 0.0, 2000.0])
        roll = np.deg2rad(roll_deg[0] + (roll_deg[1] - roll_deg[0]) * i / (n - 1))
        pts = mcf._keypoints(c, vel, roll)
        d = mcf.build_doc(cam, pts, vel, float(np.linalg.norm(c)),
                          0.5, 0.5, 0.0, rng)
        d["Time_stamp"] = 0.1 * i
        algo.solve_document(d, params={"input_noisy": True,
                                       "head_tail_solution": method})
        docs.append(d)
    return docs


def _rot_err(d):
    return ff.rotation_angle_deg(ff.body_rotation(ff._points(d)),
                                 ff.body_rotation(ff._points(d, "GT")))


def _inject_flip(d):
    """Overwrite a frame's solution with the mirror (inverted) branch of its
    GT pose -- what the solver returns when it lands on the wrong branch."""
    G = ff._points(d, "GT")
    m = ru.upright_mirror(*G)
    R_m = ff.body_rotation(np.array([G[0], G[1], m[0], m[1]]))
    P, _ = ff.pose_fit(ff.solver_inputs(d), TRUE_GEOM, R_m)
    algo.store_computed(d, P)


def _add_fin(docs, height=5.0, sigma_px=0.5, seed=1):
    """Attach an observed fin tip (``Tail_top_2D``, TEST4-style) to each
    frame: the GT tail raised ``height`` m along the GT up-vector, projected,
    plus ``sigma_px`` noise on the Noisy_GT copy."""
    rng = np.random.default_rng(seed)
    for d in docs:
        G = ff._points(d, "GT")
        n = np.cross(G[3] - G[2], G[1] - G[0])
        fx, fy, cx, cy = aio.camera_intrinsics(d["Camera_parameters"])
        top = aio.project_pixel(G[0] + height * n / np.linalg.norm(n),
                                fx, fy, cx, cy)
        d["Tail_top_2D"] = aio.variant_block(
            GT=aio.vec2(top), Noisy_GT=aio.vec2(top + rng.normal(0, sigma_px, 2)))
    return docs


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
def test_pose_residuals_match_joint_solver():
    d = _scenario(60, (20, 40), n=2)[0]
    inp = ff.solver_inputs(d)
    rng = np.random.default_rng(1)
    for ref in ("body_center", "wing_center"):
        inp["ref"] = ref
        f = ff.pose_residuals(inp, TRUE_GEOM)
        for _ in range(5):
            x = np.r_[rng.normal(size=3), inp["uv"].mean(0)]
            th = np.r_[x, np.log(TRUE_GEOM["L1"] / inp["D"]),
                       np.log(TRUE_GEOM["L1"] / TRUE_GEOM["L2"]),
                       TRUE_GEOM["alpha"]]
            ref_res = ff.js._residuals(th, inp["uv"], inp["V"], inp["D"],
                                    inp["s_uv"], inp["s_V"], inp["w"], ref)
            assert np.allclose(f(x), ref_res, rtol=1e-10, atol=1e-9)


def test_rotation_helpers():
    R = ff.body_rotation(np.array([[0, -1, 0], [0, 1, 0],
                                   [-2, 0, 0], [2, 0, 0.0]]))
    assert np.allclose(R, np.eye(3))
    flip = np.diag([-1.0, 1.0, -1.0])           # 180 deg roll about the body
    assert ff.rotation_angle_deg(R, flip) == pytest.approx(180.0)
    assert ff.rotation_angle_deg(R, R) == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# fix_flips on scenarios: strictly per frame
# --------------------------------------------------------------------------- #
def test_fix_flips_restores_injected_flips_by_the_fin():
    docs = _add_fin(_scenario(60, (20, 40)))
    for i in INJECTED:
        _inject_flip(docs[i])
        assert _rot_err(docs[i]) > 90
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == list(INJECTED)
    assert res["n_chain"] == len(docs) and res["n_fin"] == len(docs)
    assert res["n_undecided"] == 0 and res["n_velocity"] == 0
    assert max(_rot_err(d) for d in docs) < 5.0
    for i, d in enumerate(docs):
        b = d["Flip_fix"]
        assert b["switched"] is (i in INJECTED)
        # each frame's fits hold its OWN solved size
        assert b["geometry"] == pytest.approx(dict(zip(
            ("L1", "L2", "alpha"), ff._shape(ff.solved_points(d)))))
    # the switched frames' Computed 2D / Results follow the new solution
    d = docs[INJECTED[0]]
    fx, fy, cx, cy = aio.camera_intrinsics(d["Camera_parameters"])
    P = ff._points(d)
    px = aio.project_pixel(P[0], fx, fy, cx, cy)
    c2 = d["Coordinates_2D"]["p1_tail"]["Computed"]
    assert np.allclose([c2["u"], c2["v"]], px)


@pytest.mark.parametrize("view_deg", [60, 90])
def test_fix_flips_without_a_fin_leaves_the_mirror_undecided(view_deg):
    # One frame cannot tell the roll mirror apart from its keypoints alone:
    # no fin -> no decision, the solver's solution is kept (no block).
    docs = _scenario(view_deg, (8, 14), n=12)
    for i in (3, 7):
        _inject_flip(docs[i])
    before = [ff._points(d).copy() for d in docs]
    res = ff.fix_flips(docs)
    assert res["n_switched"] == 0 and res["n_fin"] == 0
    assert res["undecided_idx"] == list(range(12))
    for d, P in zip(docs, before):
        assert np.array_equal(ff._points(d), P) and d.get("Flip_fix") is None


def test_fix_flips_no_switch_when_nothing_flipped():
    docs = _add_fin(_scenario(60, (20, 40)))
    before = [ff._points(d).copy() for d in docs]
    res = ff.fix_flips(docs)
    assert res["n_switched"] == 0 and res["n_fin"] == len(docs)
    for d, P in zip(docs, before):
        assert np.array_equal(ff._points(d), P)
        assert d["Flip_fix"]["switched"] is False


def test_fix_flips_corrects_hard_rejected_frames_too():
    # A hard-rejected, inverted frame is switched too, but keeps its
    # rejection (the filter still ignores it).
    docs = _add_fin(_scenario(60, (20, 40)))
    for i in INJECTED:
        _inject_flip(docs[i])
    docs[8]["Rejection"] = dict(docs[8]["Rejection"], reject=True)
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == list(INJECTED)
    assert res["n_chain"] == len(docs) - 1
    assert res["n_rejected"] == 1 and res["n_switched_rejected"] == 1
    b = docs[8]["Flip_fix"]
    assert b["switched"] is True and b["rejected"] is True
    assert b["branch"] == "mirror"
    assert docs[8]["Rejection"]["reject"] is True
    assert _rot_err(docs[8]) < 5.0


def test_fix_flips_frame_result_ignores_every_other_frame():
    """No frame looks at any other, past or future: each frame's result is
    the same as FixFlip on that frame alone, and unchanged when every other
    frame is corrupted, rejected or unsolved."""
    docs = _add_fin(_scenario(90, (8, 14), n=12))
    for i in (2, 5, 9):
        _inject_flip(docs[i])
    full = copy.deepcopy(docs)
    ff.fix_flips(full)
    alone = []
    for d in copy.deepcopy(docs):
        ff.fix_flips([d])
        alone.append(d)
    rng = np.random.default_rng(3)
    for k in range(12):
        other = copy.deepcopy(docs)
        for j, d in enumerate(other):
            if j == k:
                continue
            if j % 3 == 0:                         # garbage, rejected
                algo.store_computed(d, ff._points(d)
                                    + rng.normal(0, 10.0, size=(4, 3)))
                d["Rejection"] = dict(d["Rejection"], reject=True)
            elif j % 3 == 1:                       # no solution
                for key in aio.KEYPOINTS_3D:
                    d["Coordinates_3D"][key]["Computed"] = None
            else:                                  # flipped
                _inject_flip(d)
        ff.fix_flips(other)
        for res in (full, alone):
            assert other[k]["Flip_fix"] == res[k]["Flip_fix"]
            assert np.array_equal(ff._points(other[k]), ff._points(res[k]))
    assert max(_rot_err(d) for d in full) < 10.0   # knife-edge accuracy


def test_fix_flips_rejected_frame_without_a_solution_is_left_alone():
    docs = _add_fin(_scenario(60, (20, 40), n=6))
    for k in aio.KEYPOINTS_3D:
        docs[3]["Coordinates_3D"][k]["Computed"] = None
    docs[3]["Rejection"] = dict(docs[3]["Rejection"], reject=True)
    docs[3]["Flip_fix"] = None
    res = ff.fix_flips(docs)
    assert res["n_rejected"] == 0 and docs[3]["Flip_fix"] is None
    assert ff.fix_frame(docs[3]) is None


@pytest.mark.parametrize("view_deg", [177, 3])
def test_fix_flips_velocity_turns_a_nose_against_v(view_deg):
    # Nose-/tail-on view: the solver can take the head/tail-reversed branch
    # (rejected BODY_AXIS_FLIPPED). Without a fin the frame's velocity
    # decides: the 180 deg-about-the-wings branch puts the nose along V.
    docs = _scenario(view_deg, (20, 40), n=12)
    d = docs[5]
    R_ht = ff.body_rotation(ff._points(d, "GT")) @ np.diag([1.0, -1.0, -1.0])
    P, _ = ff.pose_fit(ff.solver_inputs(d), TRUE_GEOM, R_ht)
    algo.store_computed(d, P)
    d["Rejection"] = dict(d["Rejection"], reject=True,
                          hard_reasons=["BODY_AXIS_FLIPPED"])
    assert _rot_err(d) > 150
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == [5] and res["n_switched_rejected"] == 1
    assert res["n_velocity"] == 1 and res["n_fin"] == 0
    assert res["undecided_idx"] == [i for i in range(12) if i != 5]
    assert d["Flip_fix"]["branch"] == "head_tail"
    assert d["Flip_fix"]["decided_by"] == "velocity"
    assert d["Flip_fix"]["chi2_head_tail"] is not None
    assert max(_rot_err(x) for x in docs) < 5.0
    # BODY_AXIS_FLIPPED was the flip's doing: the fixed frame is accepted
    assert res["unrejected_idx"] == [5]
    assert d["Rejection"]["reject"] is False
    assert d["Rejection"]["flip_fix_cleared"] == ["BODY_AXIS_FLIPPED"]
    assert d["Rejection"]["axis_dot"] > 0


def test_fix_flips_is_idempotent_and_reversible():
    docs = _add_fin(_scenario(60, (20, 40)))
    solved = [ff._points(d).copy() for d in docs]
    for i in INJECTED:
        _inject_flip(docs[i])
    injected = [ff._points(d).copy() for d in docs]
    first = ff.fix_flips(docs)
    after1 = [ff._points(d).copy() for d in docs]
    second = ff.fix_flips(docs)
    assert second["switched_idx"] == first["switched_idx"]
    for d, P in zip(docs, after1):
        assert np.allclose(ff._points(d), P)
    # the solver's own (flipped) answer is kept for the switched frames
    for i in INJECTED:
        assert np.allclose(docs[i]["Flip_fix"]["solved_P"], injected[i])
        assert np.allclose(ff.solved_points(docs[i]), injected[i])
    # an untouched frame keeps its exact solve
    assert np.array_equal(ff._points(docs[0]), solved[0])
    # an earlier switch is undone when the frame becomes undecided
    for d in docs:
        del d["Tail_top_2D"]
    ff.fix_flips(docs)
    for d, P in zip(docs, injected):
        assert np.array_equal(ff._points(d), P) and d.get("Flip_fix") is None


def test_resolve_clears_flip_fix():
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    _inject_flip(docs[5])
    ff.fix_flips(docs)
    assert docs[5]["Flip_fix"]["switched"] is True
    algo.solve_document(docs[5])
    assert docs[5]["Flip_fix"] is None


def test_fix_flips_empty_and_all_rejected():
    assert ff.fix_flips([])["n_chain"] == 0
    docs = _scenario(60, (20, 40), n=4)
    _inject_flip(docs[2])
    for d in docs:
        d["Rejection"] = dict(d["Rejection"], reject=True)
    # No fin: nothing decides, every solve kept.
    before = [ff._points(d).copy() for d in docs]
    res = ff.fix_flips(docs)
    assert res == {"n_chain": 0, "n_rejected": 4, "n_switched": 0,
                   "n_switched_rejected": 0, "n_unrejected": 0, "n_fin": 0,
                   "n_velocity": 0, "n_undecided": 4, "switched_idx": [],
                   "unrejected_idx": [], "undecided_idx": [0, 1, 2, 3],
                   "fin_conflict_idx": [], "n_fin_fit": 0, "fin_fit_idx": [],
                   "params": ff.FLIP_PARAMS}
    for d, P in zip(docs, before):
        assert np.array_equal(ff._points(d), P) and d.get("Flip_fix") is None
    # ... each frame's own fin decides it.
    res = ff.fix_flips(_add_fin(docs))
    assert res["n_fin"] == 4 and res["switched_idx"] == [2]
    assert res["n_switched_rejected"] == 1
    assert max(_rot_err(d) for d in docs) < 5.0


def test_fix_flips_ignores_retired_params():
    # an old saved run's temporal params (sigma_rot_deg, max_rate_deg_s)
    docs = _add_fin(_scenario(60, (20, 40), n=4))
    res = ff.fix_flips(docs, params={"sigma_rot_deg": 1.0,
                                     "max_rate_deg_s": 1.0,
                                     "fin_min_px": 2.0})
    assert res["params"] == dict(ff.FLIP_PARAMS, fin_min_px=2.0)


# --------------------------------------------------------------------------- #
# per-frame decision from the observed fin (tail -> tail_top)
# --------------------------------------------------------------------------- #
def test_fin_choice_follows_the_observed_fin():
    docs = _add_fin(_scenario(60, (20, 40), n=4))
    d = docs[2]
    br = ff.branch_fits(d, ff.frame_geometry(d))
    assert [b[3] for b in br] == ["solved", "mirror"]
    c, cos = ff.fin_choice(d, br)
    assert c == 0 and cos[0] > 0.95 and cos[1] < -0.5
    _inject_flip(d)
    c, cos = ff.fin_choice(d, ff.branch_fits(d, ff.frame_geometry(d)))
    assert c == 1 and cos[0] < -0.5 and cos[1] > 0.95
    # undecided: fin too short, no fin, or no branch
    assert ff.fin_choice(d, br, {"fin_min_px": 1e4}) == (None, None)
    assert ff.fin_choice(docs[0], []) == (None, None)
    del d["Tail_top_2D"]
    assert ff.fin_choice(d, br) == (None, None)


def test_frame_geometry_is_the_frames_own_solved_size():
    d = _scenario(60, (20, 40), n=2)[0]
    g = ff.frame_geometry(d)
    assert g == dict(zip(("L1", "L2", "alpha"), ff._shape(ff._points(d))))
    assert g["L1"] == pytest.approx(30.0, rel=0.05)
    for k in aio.KEYPOINTS_3D:
        d["Coordinates_3D"][k]["Computed"] = None
    assert ff.frame_geometry(d) is None


def test_fin_direction_px_matches_projected_gt_fin():
    d = _add_fin(_scenario(60, (20, 40), n=2), sigma_px=0.0)[0]
    obs = ff.fin_observation(d)
    t = d["Coordinates_2D"]["p1_tail"]
    gt = np.array([d["Tail_top_2D"]["GT"]["u"] - t["GT"]["u"],
                   d["Tail_top_2D"]["GT"]["v"] - t["GT"]["v"]])
    f = ff.fin_direction_px(d, ff._points(d, "GT"))
    assert f @ (gt / np.linalg.norm(gt)) > 0.999
    assert np.linalg.norm(obs) > ff.FLIP_PARAMS["fin_min_px"]


def test_fix_flips_fin_fixes_every_frame_even_when_all_are_flipped():
    # Every frame inverted, knife-edge: the fin fixes each frame on its own.
    docs = _scenario(90, (8, 14), n=12)
    for d in docs:
        _inject_flip(d)
    ref = ff.fix_flips(copy.deepcopy(docs))
    assert ref["n_fin"] == 0 and ref["n_switched"] == 0
    _add_fin(docs)
    res = ff.fix_flips(docs)
    assert res["n_fin"] == len(docs)
    assert res["switched_idx"] == list(range(len(docs)))
    assert res["fin_conflict_idx"] == []
    assert max(_rot_err(d) for d in docs) < 10.0   # knife-edge accuracy
    for d in docs:
        b = d["Flip_fix"]
        assert b["decided_by"] == "fin" and b["fin_agrees"] is True
        assert set(b["fin_cos"]) == {"solved", "mirror"}


@pytest.mark.parametrize("view_deg", [177, 3])
def test_fix_flips_fin_fixes_head_tail_reversed_frame(view_deg):
    docs = _add_fin(_scenario(view_deg, (20, 40), n=12))
    d = docs[5]
    R_ht = ff.body_rotation(ff._points(d, "GT")) @ np.diag([1.0, -1.0, -1.0])
    P, _ = ff.pose_fit(ff.solver_inputs(d), TRUE_GEOM, R_ht)
    algo.store_computed(d, P)
    d["Rejection"] = dict(d["Rejection"], reject=True)
    res = ff.fix_flips(docs)
    assert 5 in res["switched_idx"]
    assert d["Flip_fix"]["branch"] == "head_tail"
    assert d["Flip_fix"]["decided_by"] == "fin"
    assert max(_rot_err(x) for x in docs) < 5.0


def test_fix_flips_fin_keeps_genuinely_inverted_aircraft():
    # The fin is an observation, not an "upright" prior: an aircraft seen
    # flying upside down stays upside down.
    docs = _add_fin(_scenario(45, (170, 190), n=12))
    assert max(_rot_err(d) for d in docs) < 5.0
    res = ff.fix_flips(docs)
    assert res["n_switched"] == 0 and res["n_fin"] == len(docs)
    for i in (3, 7):
        _inject_flip(docs[i])
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == [3, 7]
    assert max(_rot_err(d) for d in docs) < 5.0


def test_fix_flips_short_fin_leaves_the_frame_undecided():
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    _inject_flip(docs[5])
    res = ff.fix_flips(docs, params={"fin_min_px": 1e4})
    assert res["n_fin"] == 0 and res["switched_idx"] == []
    assert res["n_undecided"] == 12
    assert all(d.get("Flip_fix") is None for d in docs)
    assert _rot_err(docs[5]) > 90


def test_fix_flips_reports_frames_contradicting_the_fin():
    # Mixed: a fin pointing the wrong way on one frame (e.g. a mislabelled
    # tail_top) switches that frame -- and nothing else.
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    t = docs[4]["Coordinates_2D"]["p1_tail"]["Noisy_GT"]
    top = docs[4]["Tail_top_2D"]["Noisy_GT"]
    top["u"], top["v"] = 2 * t["u"] - top["u"], 2 * t["v"] - top["v"]
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == [4] and res["fin_conflict_idx"] == []
    # with no alternative branch, the fin cannot be followed: reported (and
    # the earlier switch is undone)
    res = ff.fix_flips(docs, params={"min_branch_sep_deg": 400.0})
    assert res["switched_idx"] == [] and res["fin_conflict_idx"] == [4]
    assert docs[4]["Flip_fix"]["fin_agrees"] is False
    # its span is measured (L2 usable): no free-span fin fit is tried
    assert res["fin_fit_idx"] == [] and docs[4]["Flip_fix"]["fin_fit"] is None


def test_fix_flips_flip_fix_block_is_json_serialisable():
    import json
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    _inject_flip(docs[5])
    ff.fix_flips(docs)
    json.dumps([d["Flip_fix"] for d in docs])


def test_fix_flip_is_not_an_algo_param():
    assert "fix_flip" not in algo.DEFAULT_ALGO_PARAMS
    # a stale fix_flip key (old prefs / documents) is ignored
    assert "fix_flip" not in algo.algo_params(override={"fix_flip": True})


# --------------------------------------------------------------------------- #
# GUI: the Fix Flip button
# --------------------------------------------------------------------------- #
@pytest.fixture
def viewer():
    v = AircraftViewer(INPUT)
    v.build_figure()
    yield v
    plt.close(v.fig)


def _attach_scenario(v, docs):
    n = len(docs)
    v._scenario = {"docs": docs, "n": n, "prefix": "T_", "label": "t",
                   "camera": {"H": 1080, "W": 1920, "FOV_H": 5.0, "FOV_V": 2.8},
                   "views": [{"id": i} for i in range(n)],
                   "coords": [{} for _ in range(n)], "meta": None}
    v._last_solve_source = "Noisy_GT"
    v._frame_idx = 0
    v.doc = docs[0]


def test_viewer_scenario_rows_order_and_labels(viewer):
    # Row 1: Load Scenario | frame navigation; row 2: Solve Full | the steps
    # it runs, in its order | Save All. A wider gap separates each row's
    # groups.
    row1 = [viewer._btn_load_scn, viewer._btn_jump_prev, viewer._btn_prev,
            viewer._btn_next, viewer._btn_jump_next, viewer._btn_play]
    row2 = [viewer._btn_solve_full, viewer._btn_solve_by_frame,
            viewer._btn_fix_flip, viewer._btn_rigid_refit,
            viewer._btn_filter_all, viewer._btn_save_all]
    assert [b.label.get_text() for b in row1] == \
        ["Load\nScenario", "<<", "Prev", "Next", ">>", "Play"]
    assert [b.label.get_text() for b in row2] == \
        ["Solve\nFull", "Solve by\nFrame", "Fix\nFlip", "Rigid\nRefit",
         "Filter\nAll", "Save\nAll"]
    pos1 = [b.ax.get_position() for b in row1]
    pos2 = [b.ax.get_position() for b in row2]
    assert len({round(p.y0, 4) for p in pos1}) == 1
    assert len({round(p.y0, 4) for p in pos2}) == 1
    assert pos1[0].y0 > pos2[0].y1                 # row 1 above row 2
    assert pos1[0].x0 == pytest.approx(pos2[0].x0)  # left-aligned

    def gaps(pos):
        return [b.x0 - a.x1 for a, b in zip(pos, pos[1:])]

    g1, g2 = gaps(pos1), gaps(pos2)
    assert min(g1 + g2) > 0                        # no overlap
    # the group gaps (after Load Scenario; after Solve Full and before Save
    # All) are the widest
    assert g1[0] > max(g1[1:])
    assert min(g2[0], g2[-1]) > max(g2[1:-1])
    widths = {round(p.width, 4) for p in [pos1[0]] + pos2}
    assert len(widths) == 1 and widths.pop() < 0.07
    # both rows stay left of the main plot, and row 2 (level with the roll
    # panel's y-label, at x ~ 0.33) clear of that label
    assert max(p.x1 for p in pos1) < 0.34
    assert max(p.x1 for p in pos2) < 0.322
    # every label fits inside its button
    viewer.fig.canvas.draw()
    rnd = viewer.fig.canvas.get_renderer()
    for b in row1 + row2:
        t, a = b.label.get_window_extent(rnd), b.ax.get_window_extent(rnd)
        assert a.x0 < t.x0 and t.x1 < a.x1 and a.y0 < t.y0 and t.y1 < a.y1, \
            b.label.get_text()


def test_viewer_fix_flip_requires_solved_scenario(viewer, monkeypatch):
    shown = []
    monkeypatch.setattr(viewer, "_show_info", lambda t, m: shown.append(t))
    viewer._on_fix_flip(None)
    assert shown == ["Fix Flip"]


def test_viewer_fix_flip_switches_and_invalidates_filtering(viewer):
    docs = _add_fin(_scenario(60, (20, 40), n=16))
    _inject_flip(docs[5])
    _attach_scenario(viewer, docs)
    viewer._on_filter_all(None)
    assert viewer._scenario["filtered"] is True
    viewer._frame_idx = 5
    viewer.doc = docs[5]
    viewer._on_fix_flip(None)
    assert docs[5]["Flip_fix"]["switched"] is True
    assert _rot_err(docs[5]) < 5.0
    assert viewer._scenario["filtered"] is False
    assert all(d.get("Filtered") is None for d in docs)
    txt = viewer._status.get_text()
    assert "flip fix (per frame): 1/16 accepted + 0/0 rejected" in txt
    assert "16/16 decided by the fin, 0 by the velocity, 0 undecided" in txt
    assert "FLIP FIXED" in viewer._reject_banner.get_text()
    out = viewer._build_scenario_output()
    assert out["flip_fix"]["switched_ids"] == [5]
    # Filter All runs on the fixed solutions afterwards
    viewer._on_filter_all(None)
    assert viewer._scenario["filtered"] is True


def test_viewer_fix_flip_rejected_frame_banner_and_output(viewer):
    import json
    docs = _add_fin(_scenario(60, (20, 40), n=16))
    _inject_flip(docs[5])
    docs[5]["Rejection"] = dict(docs[5]["Rejection"], reject=True,
                                hard_reasons=["ILL_CONDITIONED"])
    _attach_scenario(viewer, docs)
    viewer._frame_idx = 5
    viewer.doc = docs[5]
    viewer._on_fix_flip(None)
    assert "0/15 accepted + 1/1 rejected frames switched;" in \
        viewer._status.get_text()
    banner = viewer._reject_banner.get_text()
    assert banner.startswith("FRAME REJECTED") and "FLIP FIXED" in banner
    out = viewer._build_scenario_output()
    json.dumps(out)
    # Everything a re-run needs is in the output.
    for key in ("scenario_source", "software", "algorithm_params",
                "weight_params", "filter_params", "frame_times_s",
                "noise_params", "computed_rejection"):
        assert key in out
    assert out["weight_params"] == viewer.weight_params
    assert len(out["frame_times_s"]) == 16
    assert out["computed_rejection"][5]["reject"] is True
    fb = out["flip_fix"]
    assert fb["switched_ids"] == [5]
    assert fb["params"] == ff.FLIP_PARAMS
    assert "frame_times_s" not in fb and "geometry" not in fb
    assert fb["frames"][5]["rejected"] is True
    assert fb["frames"][5]["branch"] == "mirror"
    # each frame's own size, held fixed in its fits
    assert fb["frames"][5]["geometry"] == pytest.approx(
        docs[5]["Flip_fix"]["geometry"])
    (s,) = fb["solved_coord_wrt_camera"]
    sp = docs[5]["Flip_fix"]["solved_P"]
    assert s["id"] == 5
    assert s["nose"] == pytest.approx([sp[1][0], -sp[1][1], sp[1][2]])


# --------------------------------------------------------------------------- #
# GUI / real data: the observed fin (TEST4 tail_top)
# --------------------------------------------------------------------------- #
TEST4 = os.path.join(ROOT, "inputs", "TEST4")
# The algorithm parameters of the reported TEST4 run (0.75 px 2D noise).
TEST4_ALGO = {"input_noisy": True, "head_tail_solution": "joint constrained",
              "velocity_source": "corrected_by_2D_vel_vec",
              "range_reference": "auto", "sigma_px": 1.0, "sigma_V_deg": 1.0,
              "L1_max": 50.0, "L2_max": 50.0, "p_value": 1e-50,
              "gate_px": 120.0}


def _test4_doc(v, scn, i, sigma_2d):
    from viewer import scenario_doc
    d = scenario_doc(scn, i)
    v._sample_noisy_doc(d, "2D", sigma_2d, frame=i)
    v._sample_noisy_doc(d, "Velocity", 0.0, frame=i)
    v._sample_noisy_doc(d, "Range", 0.0, frame=i)
    return d


def test_viewer_scenario_doc_loads_and_noises_the_fin(viewer):
    from viewer import load_scenario, scenario_doc
    scn = load_scenario(TEST4)
    d = scenario_doc(scn, 3085)
    fx, fy, cx, cy = aio.camera_intrinsics(d["Camera_parameters"])
    tt = scn["coords"][3085]["tail_top"]
    gt = d["Tail_top_2D"]["GT"]
    assert [gt["u"], gt["v"]] == pytest.approx(list(aio.project_pixel(
        np.array([tt[0], -tt[1], tt[2]]), fx, fy, cx, cy)))
    # the fin points image-up from the tail (an upright aircraft)
    assert ff.fin_observation(d) is None            # no Noisy_GT yet
    viewer._noise_seed = 0
    viewer._sample_noisy_doc(d, "2D", 0.75, frame=3085)
    obs = ff.fin_observation(d)
    assert np.linalg.norm(obs) > 40 and obs[1] < 0
    noisy = d["Tail_top_2D"]["Noisy_GT"]
    assert noisy != gt and abs(noisy["u"] - gt["u"]) < 5
    # the 4 keypoints' noise does not depend on the fin being present
    d2 = scenario_doc(scn, 3085)
    del d2["Tail_top_2D"]
    viewer._sample_noisy_doc(d2, "2D", 0.75, frame=3085)
    for k in aio.KEYPOINTS_2D:
        assert d2["Coordinates_2D"][k]["Noisy_GT"] == \
            d["Coordinates_2D"][k]["Noisy_GT"]


def test_fix_flips_test4_frame_3086_on_its_own(viewer):
    # The reported frame (display 3086, index 3085; 0.75 px): solved inverted
    # and hard-rejected. Alone -- no neighbour frames -- its fin fixes it.
    from viewer import load_scenario
    viewer._noise_seed = 0
    d = _test4_doc(viewer, load_scenario(TEST4), 3085, 0.75)
    algo.solve_document(d, params=dict(TEST4_ALGO))
    assert d["Rejection"]["reject"] is True and _rot_err(d) > 150
    res = ff.fix_flips([d])
    assert res["switched_idx"] == [0] and res["n_fin"] == 1
    assert d["Flip_fix"]["branch"] == "mirror"
    assert d["Flip_fix"]["decided_by"] == "fin"
    assert _rot_err(d) < 10.0


def _test4_solved(viewer, i):
    """TEST4 frame ``i`` (0-based) of a 3.375 px 2D / 3 deg velocity noise
    run (seed 0, confidence weights [0.5, 1]), solved."""
    from viewer import load_scenario, scenario_doc
    scn = load_scenario(TEST4)
    viewer._noise_seed = 0
    d = scenario_doc(scn, i)
    viewer._sample_noisy_doc(d, "2D", 3.375, frame=i)
    viewer._sample_noisy_doc(d, "Velocity", 3.0, frame=i)
    viewer._sample_noisy_doc(d, "Range", 0.0, frame=i)
    algo.solve_document(d, params=dict(TEST4_ALGO), weights={
        "disable_weights": False, "min_weight": 0.5, "max_weight": 1.0,
        "error2weight_relation": "linear", "probability_random_weight": 0.25})
    return d


@pytest.mark.parametrize("i", [4900, 4903])
def test_fin_fit_turns_the_fin_up_on_a_collapsed_span(viewer, i):
    # TEST4 frames 4901 / 4904 (1-based): knife-edge wings, the solve
    # collapses the 20 m span to ~3.5 m and leaves the fin pointing down.
    # At that size there is no mirror branch; freeing the span (which the
    # solver flagged unobservable) and fitting the fin puts it up.
    import json
    d = _test4_solved(viewer, i)
    solved = ff._points(d).copy()
    rej = copy.deepcopy(d["Rejection"])
    L2_solved = ff._shape(solved)[1]
    err0 = _rot_err(d)
    assert rej["reject"] is False and rej["usable"]["L2"] is False
    assert err0 > 60 and L2_solved < 4
    res = ff.fix_flips([d])
    assert res["fin_fit_idx"] == [0] and res["fin_conflict_idx"] == []
    assert res["switched_idx"] == [0] and res["n_unrejected"] == 0
    b = d["Flip_fix"]
    assert b["branch"] == "fin_fit" and b["decided_by"] == "fin"
    assert b["fin_agrees"] is True and b["fin_fit"]["used"] is True
    assert b["fin_cos"]["fin_fit"] > 0 > b["fin_cos"]["solved"]
    L1, L2, al = ff._shape(ff._points(d))
    assert L2_solved < L2 < 10 and L2 == pytest.approx(b["fin_fit"]["L2"])
    assert L1 == pytest.approx(ff._shape(solved)[0])
    assert _rot_err(d) < 40 and d["Rejection"] == rej
    json.dumps(b)
    # idempotent; disabled -> back to the reported fin conflict, solve kept
    assert ff.fix_flips([d])["fin_fit_idx"] == [0]
    res = ff.fix_flips([d], params={"fin_fit": False})
    assert res["fin_conflict_idx"] == [0] and res["fin_fit_idx"] == []
    assert np.allclose(ff._points(d), solved)
    assert d["Flip_fix"]["fin_fit"] is None


def test_viewer_fix_flip_reports_and_saves_the_fin_fit(viewer):
    import json
    d = _test4_solved(viewer, 4903)
    _attach_scenario(viewer, [d])
    viewer._on_fix_flip(None)
    txt = viewer._status.get_text()
    assert "1 refit to the fin with a free span (frames 1)" in txt
    assert "contradict" not in txt
    assert "FLIP FIXED (fin fit)" in \
        viewer._reject_banner.get_text()
    out = viewer._build_scenario_output()
    assert out["flip_fix"]["fin_fit_ids"] == [0]
    assert out["flip_fix"]["frames"][0]["fin_fit"]["used"] is True
    json.dumps(out)


def test_viewer_fix_flip_status_and_output_with_fin(viewer):
    docs = _add_fin(_scenario(90, (8, 14), n=12))
    for d in docs:
        _inject_flip(d)
    _attach_scenario(viewer, docs)
    viewer._on_fix_flip(None)
    txt = viewer._status.get_text()
    assert "12/12 accepted + 0/0 rejected" in txt
    assert "12/12 decided by the fin" in txt
    assert "contradict" not in txt
    out = viewer._build_scenario_output()
    assert out["flip_fix"]["switched_ids"] == list(range(12))
    assert out["flip_fix"]["frames"][0]["decided_by"] == "fin"


# --------------------------------------------------------------------------- #
# un-rejecting frames whose rejection was the flip
# --------------------------------------------------------------------------- #
def _reject(d, hard, soft=("ROLL_UNOBSERVABLE",)):
    d["Rejection"] = dict(d["Rejection"], reject=True, hard_reasons=list(hard),
                          soft_reasons=list(soft),
                          reasons=list(hard) + list(soft),
                          usable={k: False for k in ("L1", "L2", "alpha",
                                                     "rotation", "position")})


def test_fix_flips_unrejects_a_frame_rejected_for_its_flip():
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    _inject_flip(docs[5])
    _reject(docs[5], ["BODY_AXIS_FLIPPED", "FIT_INCONSISTENT"])
    solved_rej = copy.deepcopy(docs[5]["Rejection"])
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == [5] and res["unrejected_idx"] == [5]
    assert res["n_unrejected"] == 1 and res["n_rejected"] == 1
    r = docs[5]["Rejection"]
    assert r["reject"] is False and r["hard_reasons"] == []
    assert r["reasons"] == r["soft_reasons"] == ["ROLL_UNOBSERVABLE"]
    assert r["flip_fix_cleared"] == ["BODY_AXIS_FLIPPED", "FIT_INCONSISTENT"]
    assert r["usable"] == {"L1": False, "L2": False, "alpha": False,
                           "rotation": False, "position": True}
    b = docs[5]["Flip_fix"]
    assert b["unrejected"] is True and b["solved_rejection"] == solved_rej
    chk = b["unreject"]
    assert chk["curable"] and chk["geometry_ok"] and chk["axis_dot"] > 0
    assert chk["chi2"] <= chk["chi2_threshold"] and chk["dof"] == 5
    assert ff.solved_rejection(docs[5]) == solved_rej
    # the trajectory filter now measures it
    assert tf._measured_stats(docs[5]) is not None
    # idempotent: still a passenger by the solver's verdict
    res2 = ff.fix_flips(docs)
    assert res2["unrejected_idx"] == [5] and res2["n_chain"] == 11
    assert docs[5]["Rejection"] == r
    # unreject off restores the solver's verdict
    res3 = ff.fix_flips(docs, params={"unreject": False})
    assert res3["unrejected_idx"] == [] and res3["switched_idx"] == [5]
    assert docs[5]["Rejection"] == solved_rej
    assert docs[5]["Flip_fix"]["unrejected"] is False
    # a re-solve drops it all
    ff.fix_flips(docs)
    algo.solve_document(docs[5])
    assert docs[5]["Flip_fix"] is None
    assert docs[5]["Rejection"].get("flip_fix_cleared") is None


@pytest.mark.parametrize("hard", [["ILL_CONDITIONED"],
                                  ["FIT_INCONSISTENT", "SOLVER_FAILED"],
                                  ["DROPPED"], [],
                                  # the frame's own size is the bad part: a
                                  # switch keeping it cannot cure these
                                  ["BOUND_ACTIVE"], ["L2_RANGE_NOT_MET"],
                                  ["NONPHYSICAL"],
                                  ["BODY_AXIS_FLIPPED", "BOUND_ACTIVE"]])
def test_fix_flips_keeps_rejections_the_flip_did_not_cause(hard):
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    _inject_flip(docs[5])
    _reject(docs[5], hard)
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == [5] and res["unrejected_idx"] == []
    assert docs[5]["Rejection"]["reject"] is True
    assert docs[5]["Flip_fix"]["unreject"]["curable"] is False


def test_fix_flips_keeps_rejection_when_corrected_pose_fails_the_checks():
    docs = _add_fin(_scenario(60, (20, 40), n=12))
    _inject_flip(docs[5])
    _reject(docs[5], ["FIT_INCONSISTENT"])
    # the frame's own 40 m span is outside its L2 box
    docs[5]["Algorithm_parameters"] = dict(
        docs[5]["Algorithm_parameters"], L2_min=1.0, L2_max=20.0)
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == [5] and res["unrejected_idx"] == []
    assert docs[5]["Flip_fix"]["unreject"]["geometry_ok"] is False
    assert docs[5]["Rejection"]["reject"] is True
    # ... or the chi-square test
    docs[5]["Algorithm_parameters"] = dict(
        docs[5]["Algorithm_parameters"], L2_min=None, L2_max=None,
        p_value=1.0 - 1e-12)
    res = ff.fix_flips(docs)
    chk = docs[5]["Flip_fix"]["unreject"]
    assert chk["geometry_ok"] and chk["chi2"] > chk["chi2_threshold"]
    assert res["unrejected_idx"] == [] and docs[5]["Rejection"]["reject"]


def test_viewer_fix_flip_unrejected_frame(viewer):
    import json
    docs = _add_fin(_scenario(60, (20, 40), n=16))
    _inject_flip(docs[5])
    _reject(docs[5], ["BODY_AXIS_FLIPPED", "FIT_INCONSISTENT"])
    _attach_scenario(viewer, docs)
    viewer._frame_idx = 5
    viewer.doc = docs[5]
    viewer._on_fix_flip(None)
    assert "0/15 accepted + 1/1 rejected frames switched (1 of them now " \
           "accepted)" in viewer._status.get_text()
    banner = viewer._reject_banner.get_text()
    assert banner.startswith("accepted") and \
        "FLIP FIXED (was rejected: BODY_AXIS_FLIPPED, FIT_INCONSISTENT)" \
        in banner
    assert "Cleared      BODY_AXIS_FLIPPED, FIT_INCONSISTENT (flip fix)" in \
        viewer._rejection_lines(docs[5]["Rejection"])
    out = viewer._build_scenario_output()
    json.dumps(out)
    fb = out["flip_fix"]
    assert fb["switched_ids"] == [5] and fb["unrejected_ids"] == [5]
    assert fb["frames"][5]["unrejected"] is True
    assert fb["frames"][5]["solved_rejection"]["reject"] is True
    assert out["computed_rejection"][5]["reject"] is False
    viewer._on_filter_all(None)
    assert viewer._scenario["filtered"] is True
