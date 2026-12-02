"""Smoke/behaviour tests for the algorithm-comparison benchmark."""
import os

import numpy as np
import pytest

import main_compare_algorithms as ca


def test_algorithm_set_is_three():
    assert ca.ALGORITHMS == ["#1", "#2", "Joint with wings"]

def test_run_structure_and_lengths():
    res = ca.run([(5.0, 2.0)], [0.5], n_trials=3, seed=1)
    assert set(res) == {(0.5, 5.0, 2.0)}
    acc = res[(0.5, 5.0, 2.0)]
    assert set(acc) == set(ca.ALGORITHMS)
    for a in ca.ALGORITHMS:
        assert len(acc[a]) == 3                 # one Err per sample
        assert all(isinstance(e, float) for e in acc[a])

def test_alpha_and_noise_grid_keys():
    res = ca.run([(0.0, 0.0), (5.0, 2.0)], [0.3, 0.8], n_trials=2, seed=2)
    assert set(res) == {(0.3, 0.0, 0.0), (0.3, 5.0, 2.0),
                        (0.8, 0.0, 0.0), (0.8, 5.0, 2.0)}

def test_noise_free_all_algorithms_accurate():
    res = ca.run([(0.0, 0.0)], [0.5], n_trials=5, seed=0)
    acc = res[(0.5, 0.0, 0.0)]
    for a in ca.ALGORITHMS:
        assert np.mean(acc[a]) < 0.05, a

def test_noise_produces_error():
    res = ca.run([(10.0, 5.0)], [0.5], n_trials=5, seed=2)
    acc = res[(0.5, 10.0, 5.0)]
    for a in ca.ALGORITHMS:
        assert np.mean(acc[a]) > 0.0, a

def test_joint_better_at_offset_alpha():
    # At alpha != 0.5 the wings are off the body midpoint, so the sequential
    # solvers' midpoint assumption mislocates the wingtips -> larger Err; the
    # joint fit estimates the attachment point (noise-free isolates this).
    res = ca.run([(0.0, 0.0)], [0.8], n_trials=20, seed=3)
    acc = res[(0.8, 0.0, 0.0)]
    joint = np.mean(acc["Joint with wings"])
    seq = min(np.mean(acc[a]) for a in ["#1", "#2"])
    assert joint < seq

def test_mean_std_helper_population_std():
    res = ca.run([(5.0, 2.0)], [0.5], n_trials=6, seed=7)
    acc = res[(0.5, 5.0, 2.0)]
    ms = ca._mean_std(acc)
    for a in ca.ALGORITHMS:
        mean, std = ms[a]
        assert mean == pytest.approx(float(np.mean(acc[a])))
        assert std == pytest.approx(float(np.std(acc[a])))   # ddof=0

def test_error_table_csv(tmp_path):
    res = ca.run([(0.0, 0.0), (10.0, 5.0)], [0.3, 0.5], n_trials=2, seed=5)
    out = str(tmp_path / "table.csv")
    ca.write_error_table_csv(res, 2, out)
    lines = open(out).read().splitlines()
    header = lines[0]
    for col in ["alpha", "sigma_px", "sigma_vdeg", "n_samples",
                "mean_err_1_m", "mean_err_2_m", "mean_err_joint_m",
                "std_err_1_m", "std_err_2_m", "std_err_joint_m"]:
        assert col in header
    assert len(lines) == 1 + 4          # header + 2 alphas x 2 noise settings

def test_histogram_image_written(tmp_path):
    res = ca.run([(10.0, 5.0)], [0.3, 0.5, 0.8], n_trials=3, seed=6)
    out = str(tmp_path / "hist.png")
    ca.plot_histograms(res, [0.3, 0.5, 0.8], (10.0, 5.0), 3, out)
    assert os.path.exists(out) and os.path.getsize(out) > 0
