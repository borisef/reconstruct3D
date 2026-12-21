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
def _scenario(view_deg, roll_deg, n=30, seed=0, method="joint constrained",
              params=None):
    """A solved 30-frame scenario: 30 m x 40 m aircraft at ~2 km flying along
    x, its body at ``view_deg`` to the line of sight, roll ramping over
    ``roll_deg``; 0.5 px / 0.5 deg noise, 0.1 s frames.

    With a moderate roll the aircraft is upright (its fin points toward
    camera-up), so FixFlip's up check keeps the right branch; with a roll near
    180 deg it genuinely flies inverted (fin down)."""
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
        p = {"input_noisy": True, "head_tail_solution": method}
        if params:
            p.update(params)
        algo.solve_document(d, params=p)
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


def test_fin_up_score_is_the_cameras_up_component_of_the_fin():
    d = _scenario(60, (20, 40), n=2)[0]
    G = ff._points(d, "GT")
    assert ff.fin_up_score(G) > 0.5                 # upright aircraft: fin up
    m = ru.upright_mirror(*G)
    assert ff.fin_up_score(np.array([G[0], G[1], m[0], m[1]])) < -0.5
    assert ff.fin_up_score(np.full((4, 3), 1.0)) is None    # degenerate


# --------------------------------------------------------------------------- #
# fix_flips on scenarios: strictly per frame
# --------------------------------------------------------------------------- #
def test_fix_flips_restores_injected_flips_by_the_up_check():
    docs = _scenario(60, (20, 40))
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
def test_fix_flips_up_check_fixes_the_roll_mirror(view_deg):
    # The roll mirror is resolved from the 3D solution alone (no fin keypoint,
    # no other frame): the branch whose fin points up is chosen.
    docs = _scenario(view_deg, (8, 14), n=12)
    for i in (3, 7):
        _inject_flip(docs[i])
    res = ff.fix_flips(docs)
    assert {3, 7} <= set(res["switched_idx"])
    assert res["n_undecided"] == 0 and res["n_velocity"] == 0
    assert max(_rot_err(d) for d in docs) < 10.0
    for d in docs:
        assert d["Flip_fix"]["decided_by"] == "fin"
        assert ff.fin_up_score(ff._points(d)) > 0        # every frame upright


def test_fix_flips_no_switch_when_nothing_flipped():
    docs = _scenario(60, (20, 40))
    before = [ff._points(d).copy() for d in docs]
    res = ff.fix_flips(docs)
    assert res["n_switched"] == 0 and res["n_fin"] == len(docs)
    for d, P in zip(docs, before):
        assert np.array_equal(ff._points(d), P)
        assert d["Flip_fix"]["switched"] is False


def test_fix_flips_corrects_hard_rejected_frames_too():
    # A hard-rejected, inverted frame is switched too, but keeps its
    # rejection (the filter still ignores it).
    docs = _scenario(60, (20, 40))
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
    docs = _scenario(90, (8, 14), n=12)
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
    docs = _scenario(60, (20, 40), n=6)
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
    # (rejected BODY_AXIS_FLIPPED). The frame's velocity decides: the 180
    # deg-about-the-wings branch puts the nose along V.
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
    assert res["n_velocity"] == 1 and res["n_undecided"] == 0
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
    docs = _scenario(60, (20, 40))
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
    # an earlier switch is undone when the frame becomes undecided: with no
    # distinct mirror branch the injected (fin-down) frames cannot be decided,
    # so their switch is reverted to the solver's own (flipped) answer
    ff.fix_flips(docs, params={"min_branch_sep_deg": 400.0})
    for i in INJECTED:
        assert np.array_equal(ff._points(docs[i]), injected[i])
        assert docs[i].get("Flip_fix") is None
    assert np.array_equal(ff._points(docs[0]), solved[0])   # untouched frame


def test_resolve_clears_flip_fix():
    docs = _scenario(60, (20, 40), n=12)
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
    res = ff.fix_flips(docs)
    # each rejected frame's own up check decides it; the inverted one switches
    assert res["n_chain"] == 0 and res["n_rejected"] == 4
    assert res["switched_idx"] == [2] and res["n_switched_rejected"] == 1
    assert res["n_fin"] == 4 and res["n_undecided"] == 0
    assert "fin_fit_idx" not in res and "n_fin_fit" not in res
    assert max(_rot_err(d) for d in docs) < 5.0


def test_fix_flips_ignores_retired_params():
    # an old saved run's temporal / observed-fin params are ignored; a current
    # one is applied
    docs = _scenario(60, (20, 40), n=4)
    res = ff.fix_flips(docs, params={"sigma_rot_deg": 1.0,
                                     "fin_min_px": 2.0,
                                     "fin_min_up_gap": 0.4})
    assert res["params"] == dict(ff.FLIP_PARAMS, fin_min_up_gap=0.4)


# --------------------------------------------------------------------------- #
# per-frame decision from the hypothetical fin (which way it points vs up)
# --------------------------------------------------------------------------- #
def test_fin_choice_picks_the_branch_whose_fin_points_up():
    docs = _scenario(60, (20, 40), n=4)
    d = docs[2]
    br = ff.branch_fits(d, ff.frame_geometry(d))
    assert [b[3] for b in br] == ["solved", "mirror"]
    c, up = ff.fin_choice(d, br)
    assert c == 0 and up[0] > 0.5 and up[1] < -0.5
    _inject_flip(d)
    c, up = ff.fin_choice(d, ff.branch_fits(d, ff.frame_geometry(d)))
    assert c == 1 and up[1] > 0.5 and up[0] < -0.5
    # undecided: no branch, or the best does not beat the next by the gap
    assert ff.fin_choice(docs[0], []) == (None, None)
    assert ff.fin_choice(d, br, {"fin_min_up_gap": 3.0})[0] is None


def test_frame_geometry_is_the_frames_own_solved_size():
    d = _scenario(60, (20, 40), n=2)[0]
    g = ff.frame_geometry(d)
    assert g == dict(zip(("L1", "L2", "alpha"), ff._shape(ff._points(d))))
    assert g["L1"] == pytest.approx(30.0, rel=0.05)
    for k in aio.KEYPOINTS_3D:
        d["Coordinates_3D"][k]["Computed"] = None
    assert ff.frame_geometry(d) is None


def test_fix_flips_up_check_fixes_every_frame_even_when_all_are_flipped():
    # Every frame inverted, knife-edge: the up check fixes each on its own.
    docs = _scenario(90, (8, 14), n=12)
    for d in docs:
        _inject_flip(d)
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
def test_fix_flips_velocity_fixes_head_tail_reversed_frame(view_deg):
    docs = _scenario(view_deg, (20, 40), n=12)
    d = docs[5]
    R_ht = ff.body_rotation(ff._points(d, "GT")) @ np.diag([1.0, -1.0, -1.0])
    P, _ = ff.pose_fit(ff.solver_inputs(d), TRUE_GEOM, R_ht)
    algo.store_computed(d, P)
    d["Rejection"] = dict(d["Rejection"], reject=True)
    res = ff.fix_flips(docs)
    assert 5 in res["switched_idx"]
    assert d["Flip_fix"]["branch"] == "head_tail"
    assert d["Flip_fix"]["decided_by"] == "velocity"
    assert max(_rot_err(x) for x in docs) < 5.0


def test_fix_flips_up_check_flips_a_genuinely_inverted_aircraft():
    # The up check is an "upright" prior (the four keypoints alone cannot tell
    # the roll mirror apart): an aircraft that really flies inverted is turned
    # upright -- the documented scope limit. The trajectories FixFlip is used
    # on stay within ~13 deg of camera-up, so this does not occur there.
    docs = _scenario(45, (170, 190), n=12)
    assert max(_rot_err(d) for d in docs) < 5.0     # the solve matches GT (down)
    res = ff.fix_flips(docs)
    assert res["n_switched"] == len(docs)           # ... but the up check flips
    assert min(_rot_err(d) for d in docs) > 90       # it to upright (away from GT)
    for d in docs:
        assert ff.fin_up_score(ff._points(d)) > 0


def test_fix_flips_flip_fix_block_is_json_serialisable():
    import json
    docs = _scenario(60, (20, 40), n=12)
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
    docs = _scenario(60, (20, 40), n=16)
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
    docs = _scenario(60, (20, 40), n=16)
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
    assert "fin_fit_ids" not in fb
    assert fb["frames"][5]["rejected"] is True
    assert fb["frames"][5]["branch"] == "mirror"
    # each frame's own size, held fixed in its fits
    assert fb["frames"][5]["geometry"] == pytest.approx(
        docs[5]["Flip_fix"]["geometry"])
    (s,) = fb["solved_coord_wrt_camera"]
    sp = docs[5]["Flip_fix"]["solved_P"]
    assert s["id"] == 5
    assert s["nose"] == pytest.approx([sp[1][0], -sp[1][1], sp[1][2]])


def test_viewer_fix_flip_status_and_output(viewer):
    # Relax the size sanity limits: at this broadside view (90 deg) the wingspan
    # is poorly observable and the fit drifts, so the absolute L1/L2 bounds and a
    # tight plausible-L max would reject a frame -- beside the point here (we are
    # checking the flip-fix status/output, not the solve verdict).
    docs = _scenario(90, (8, 14), n=12,
                     params={"L1_min": None, "L1_max": None,
                             "L2_min": None, "L2_max": None,
                             "plausible_L_max": 200.0})
    for d in docs:
        _inject_flip(d)
    _attach_scenario(viewer, docs)
    viewer._on_fix_flip(None)
    txt = viewer._status.get_text()
    assert "12/12 accepted + 0/0 rejected" in txt
    assert "12/12 decided by the fin" in txt
    assert "fin down" not in txt
    out = viewer._build_scenario_output()
    assert out["flip_fix"]["switched_ids"] == list(range(12))
    assert out["flip_fix"]["frames"][0]["decided_by"] == "fin"


# --------------------------------------------------------------------------- #
# GUI / real data: TEST4 (no fin keypoint is used -- the up check decides)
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


def test_viewer_scenario_doc_loads_and_noises_the_fin_tip(viewer):
    # The fin tip (tail_top) is an illustration-only keypoint: loaded and noised
    # for drawing, but the solvers and FixFlip do not use it.
    from viewer import load_scenario, scenario_doc
    scn = load_scenario(TEST4)
    d = scenario_doc(scn, 3085)
    fx, fy, cx, cy = aio.camera_intrinsics(d["Camera_parameters"])
    tt = scn["coords"][3085]["tail_top"]
    gt = d["Tail_top_2D"]["GT"]
    assert [gt["u"], gt["v"]] == pytest.approx(list(aio.project_pixel(
        np.array([tt[0], -tt[1], tt[2]]), fx, fy, cx, cy)))
    assert (d.get("Tail_top_2D") or {}).get("Noisy_GT") is None
    viewer._noise_seed = 0
    viewer._sample_noisy_doc(d, "2D", 0.75, frame=3085)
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
    # and hard-rejected. Alone -- no neighbour frames -- the up check fixes it.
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
def test_fix_flips_leaves_a_collapsed_span_frame_undecided(viewer, i):
    # TEST4 frames 4901 / 4904 (1-based): knife-edge wings, the solve collapses
    # the 20 m span to ~3.5 m. At that size there is no distinct mirror branch,
    # so FixFlip leaves the frame undecided -- Rigid Refit, with the rigid span,
    # gives it a mirror and the up check fixes it there (see test_rigid_refit).
    d = _test4_solved(viewer, i)
    assert ff._shape(ff._points(d))[1] < 4 and _rot_err(d) > 60
    before = ff._points(d).copy()
    res = ff.fix_flips([d])
    assert res["undecided_idx"] == [0] and res["switched_idx"] == []
    assert d.get("Flip_fix") is None
    assert np.array_equal(ff._points(d), before)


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
    docs = _scenario(60, (20, 40), n=12)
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
    docs = _scenario(60, (20, 40), n=12)
    _inject_flip(docs[5])
    _reject(docs[5], hard)
    res = ff.fix_flips(docs)
    assert res["switched_idx"] == [5] and res["unrejected_idx"] == []
    assert docs[5]["Rejection"]["reject"] is True
    assert docs[5]["Flip_fix"]["unreject"]["curable"] is False


def test_fix_flips_keeps_rejection_when_corrected_pose_fails_the_checks():
    docs = _scenario(60, (20, 40), n=12)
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
    docs = _scenario(60, (20, 40), n=16)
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
