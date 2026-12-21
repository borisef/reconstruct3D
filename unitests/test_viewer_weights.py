"""Tests for per-keypoint confidence weights (Set Weights / ShowWeights)."""
import os

import numpy as np
import pytest
import matplotlib.pyplot as plt

import aircraft_io as aio
import main as algo
from main import DEFAULT_WEIGHT_PARAMS, WEIGHT_RELATION_OPTIONS
from viewer import AircraftViewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "inputs", "aircraft_input.json")


@pytest.fixture
def viewer(tmp_path):
    v = AircraftViewer(INPUT, prefs_path=str(tmp_path / "prefs.json"))
    v.build_figure()
    yield v
    plt.close(v.fig)


# ── algo: weight_params ───────────────────────────────────────────────────────

def test_weight_defaults():
    assert DEFAULT_WEIGHT_PARAMS["disable_weights"] is False
    assert DEFAULT_WEIGHT_PARAMS["min_weight"] == 0.5
    assert DEFAULT_WEIGHT_PARAMS["max_weight"] == 1.0
    assert DEFAULT_WEIGHT_PARAMS["error2weight_relation"] == "linear"
    assert DEFAULT_WEIGHT_PARAMS["probability_random_weight"] == 0.25
    assert WEIGHT_RELATION_OPTIONS == ["linear", "pow2", "sqrt"]

def test_weight_params_validates_relation():
    with pytest.raises(ValueError):
        algo.weight_params(override={"error2weight_relation": "cube"})

def test_weight_params_validates_number():
    with pytest.raises(ValueError):
        algo.weight_params(override={"min_weight": "x"})


# ── algo: compute_weights ─────────────────────────────────────────────────────

def _doc():
    return aio.load_json(INPUT)

def test_compute_weights_none_when_disabled():
    wp = algo.weight_params(override={"disable_weights": True})
    assert algo.compute_weights(_doc(), wp) is None

def test_compute_weights_direction_and_bounds():
    doc = _doc()
    wp = algo.weight_params(override={"disable_weights": False,
                                      "probability_random_weight": 0.0,
                                      "error2weight_relation": "linear",
                                      "min_weight": 0.1, "max_weight": 1.0})
    w = algo.compute_weights(doc, wp, "Noisy_GT")
    assert set(w) == set(aio.KEYPOINTS_2D)
    assert all(0.1 - 1e-9 <= v <= 1.0 + 1e-9 for v in w.values())
    # large offset -> small weight: smallest error -> max_weight, largest -> min
    errs = {}
    for n in aio.KEYPOINTS_2D:
        g = doc["Coordinates_2D"][n]["GT"]; z = doc["Coordinates_2D"][n]["Noisy_GT"]
        errs[n] = np.hypot(z["u"] - g["u"], z["v"] - g["v"])
    assert w[min(errs, key=errs.get)] == pytest.approx(1.0)
    assert w[max(errs, key=errs.get)] == pytest.approx(0.1)

def test_compute_weights_relation_changes_mid_values():
    doc = _doc()
    base = {"disable_weights": False, "probability_random_weight": 0.0,
            "min_weight": 0.1, "max_weight": 1.0}
    lin = algo.compute_weights(doc, algo.weight_params(
        override=dict(base, error2weight_relation="linear")), "Noisy_GT")
    sq = algo.compute_weights(doc, algo.weight_params(
        override=dict(base, error2weight_relation="sqrt")), "Noisy_GT")
    # endpoints identical, interior differs (sqrt lifts the mid weights)
    diff = [abs(lin[n] - sq[n]) for n in aio.KEYPOINTS_2D]
    assert max(diff) > 1e-3

def test_compute_weights_reproducible():
    doc = _doc()
    wp = algo.weight_params(override={"disable_weights": False,
                                      "probability_random_weight": 1.0})
    a = algo.compute_weights(doc, wp, "Noisy_GT")
    b = algo.compute_weights(doc, wp, "Noisy_GT")
    assert a == b                      # seeded from the offset -> stable


# ── solve_document wiring ─────────────────────────────────────────────────────

def test_solve_stores_weights_when_enabled():
    doc = _doc()
    wp = algo.weight_params(override={"disable_weights": False,
                                      "probability_random_weight": 0.0})
    algo.solve_document(doc, params={"head_tail_solution": "joint constrained",
                                     "input_noisy": True}, weights=wp)
    assert doc["Weights"] is not None
    assert set(doc["Weights"]) == set(aio.KEYPOINTS_2D)

def test_solve_weights_none_when_disabled():
    doc = _doc()
    algo.solve_document(doc, params={"head_tail_solution": "joint constrained",
                                     "input_noisy": True},
                        weights=algo.weight_params(
                            override={"disable_weights": True}))
    assert doc["Weights"] is None

def test_non_joint_solve_clears_weights():
    doc = _doc()
    wp = algo.weight_params(override={"disable_weights": False})
    algo.solve_document(doc, params={"head_tail_solution": "joint constrained"},
                        weights=wp)
    algo.solve_document(doc, params={"head_tail_solution": "#1"}, weights=wp)
    assert doc["Weights"] is None


# ── viewer UI ─────────────────────────────────────────────────────────────────

def test_set_weights_button_exists(viewer):
    assert viewer._btn_weights.label.get_text() == "Set Weights"

def test_show_weights_checkbox_exists(viewer):
    assert viewer._showw_check.labels[0].get_text() == "ShowWeights"

def test_show_weights_toggle(viewer):
    assert viewer.show_weights is False
    viewer._on_show_weights("ShowWeights")
    assert viewer.show_weights is True

def test_set_weights_updates_state_and_doc(viewer):
    viewer._ask_weight_params = lambda: {"disable_weights": False,
                                         "error2weight_relation": "pow2",
                                         "min_weight": 0.2, "max_weight": 0.9,
                                         "probability_random_weight": 0.0}
    viewer._on_set_weights(None)
    assert viewer.weight_params["error2weight_relation"] == "pow2"
    assert viewer.weight_params["disable_weights"] is False
    assert viewer.doc["Weight_parameters"] == viewer.weight_params
    assert "[weights:" in viewer._status.get_text()

def test_set_weights_cancel_changes_nothing(viewer):
    before = dict(viewer.weight_params)
    viewer._ask_weight_params = lambda: None
    viewer._on_set_weights(None)
    assert viewer.weight_params == before

def test_weight_params_persisted_across_runs(tmp_path):
    pref = str(tmp_path / "p.json")
    v = AircraftViewer(INPUT, prefs_path=pref); v.build_figure()
    v._ask_weight_params = lambda: {"disable_weights": False,
                                    "error2weight_relation": "sqrt",
                                    "min_weight": 0.3, "max_weight": 1.0,
                                    "probability_random_weight": 0.1}
    v._on_set_weights(None)
    plt.close(v.fig)
    v2 = AircraftViewer(INPUT, prefs_path=pref); v2.build_figure()
    try:
        assert v2.weight_params["error2weight_relation"] == "sqrt"
        assert v2.weight_params["min_weight"] == 0.3
        # algo params still restored from the same prefs file
        assert "head_tail_solution" in v2.algo_params
    finally:
        plt.close(v2.fig)

def test_2d_views_render_with_show_weights(viewer):
    viewer.weight_params = algo.weight_params(
        override={"disable_weights": False, "probability_random_weight": 0.0})
    viewer.show_weights = True
    for view in ["2D", "2D results"]:
        viewer._on_view(view)      # overlay path must not raise
