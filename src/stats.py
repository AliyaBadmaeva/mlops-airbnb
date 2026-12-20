"""Сравнение двух моделей по MAE: bootstrap-интервалы и тесты значимости."""

from __future__ import annotations

import numpy as np


def _abs_errors(y_true, y_pred) -> np.ndarray:
    return np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))


def _bootstrap_means(values: np.ndarray, n_boot: int, seed: int, chunk: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        means.append(values[idx].mean(axis=1))
    return np.concatenate(means)


def bootstrap_mae(y_true, y_pred, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> dict:
    """MAE и её percentile-интервал."""
    errors = _abs_errors(y_true, y_pred)
    boot = _bootstrap_means(errors, n_boot, seed)
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"mae": float(errors.mean()), "ci_low": float(low), "ci_high": float(high)}


def paired_bootstrap(y_true, pred_a, pred_b, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> dict:
    """Разница MAE_A − MAE_B на одних и тех же объектах (> 0 — модель B лучше).

    Объекты ресэмплируются вместе для обеих моделей (парный bootstrap).
    p-value — двусторонний: доля bootstrap-разниц по другую сторону от нуля, ×2
    (не меньше 1/n_boot: точнее bootstrap не различает).
    """
    diff = _abs_errors(y_true, pred_a) - _abs_errors(y_true, pred_b)
    boot = _bootstrap_means(diff, n_boot, seed)
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    p_value = min(1.0, max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / n_boot))
    return {"diff": float(diff.mean()), "ci_low": float(low), "ci_high": float(high),
            "p_value": float(p_value), "boot": boot}


def permutation_test(y_true, pred_a, pred_b, n_perm: int = 5000, seed: int = 42) -> float:
    """Парный перестановочный тест (sign-flip): H0 — у моделей одинаковая MAE."""
    diff = _abs_errors(y_true, pred_a) - _abs_errors(y_true, pred_b)
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, n_perm, 200):
        signs = rng.choice([-1.0, 1.0], size=(min(200, n_perm - start), len(diff)))
        hits += int((np.abs((signs * diff).mean(axis=1)) >= observed).sum())
    return (hits + 1) / (n_perm + 1)
