import numpy as np

from src.stats import bootstrap_mae, paired_bootstrap, permutation_test

rng = np.random.default_rng(0)
Y = rng.uniform(50, 300, size=500)
NOISY = Y + rng.normal(0, 40, size=500)
CLOSE = Y + rng.normal(0, 10, size=500)


def test_bootstrap_mae_interval_contains_point():
    result = bootstrap_mae(Y, NOISY, n_boot=500)
    assert result["ci_low"] <= result["mae"] <= result["ci_high"]


def test_same_predictions_no_difference():
    result = paired_bootstrap(Y, NOISY, NOISY, n_boot=300)
    assert result["diff"] == 0 and result["p_value"] == 1.0


def test_better_model_detected():
    result = paired_bootstrap(Y, NOISY, CLOSE, n_boot=500)
    assert result["ci_low"] > 0 and result["p_value"] < 0.01
    assert permutation_test(Y, NOISY, CLOSE, n_perm=500) < 0.01


def test_reproducible_with_seed():
    a = paired_bootstrap(Y, NOISY, CLOSE, n_boot=200, seed=1)
    b = paired_bootstrap(Y, NOISY, CLOSE, n_boot=200, seed=1)
    assert a["ci_low"] == b["ci_low"] and a["ci_high"] == b["ci_high"]
