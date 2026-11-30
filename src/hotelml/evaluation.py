"""Métricas, intervalos bootstrap, calibração e decisão por risco de Bayes."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, log_loss, roc_auc_score)

from . import config as C


def ece(y, p, bins=10):
    """Expected Calibration Error com bins de largura fixa."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(err)


def expected_cost(y, pred):
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    return float((C.COST_FP * fp + C.COST_FN * fn) / len(y))


def all_metrics(y, s, is_prob=True, threshold=0.5):
    out = {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
    if is_prob:
        pred = (s >= threshold).astype(int)
        out.update(accuracy=accuracy_score(y, pred), f1=f1_score(y, pred),
                   brier=brier_score_loss(y, s), log_loss=log_loss(y, np.clip(s, 1e-6, 1 - 1e-6)),
                   ece=ece(y, s), cost_t05=expected_cost(y, pred))
    return out


def bootstrap_ci(y, s, fn, B=500, seed=C.SEED, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        vals[b] = fn(y[i], s[i])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(y, s1, s2, fn=roc_auc_score, B=500, seed=C.SEED):
    """IC 95% de fn(s1) - fn(s2) com as mesmas reamostras (teste pareado)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        d[b] = fn(y[i], s1[i]) - fn(y[i], s2[i])
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def bayes_threshold(c_fp=C.COST_FP, c_fn=C.COST_FN):
    """Prever 'cancela' sse p*c_fn > (1-p)*c_fp  <=>  p > c_fp / (c_fp + c_fn)."""
    return c_fp / (c_fp + c_fn)


def cost_curve(y, p, grid=None):
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    return grid, np.array([expected_cost(y, (p >= t).astype(int)) for t in grid])
