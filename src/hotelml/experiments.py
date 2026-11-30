"""Diagnósticos empíricos: curvas de aprendizado/validação, decomposição viés-variância,
correlação entre árvores e sensibilidade a hiperparâmetros dos ensembles."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from . import config as C
from .models import make_cart, make_logreg, make_rf, score_of


def learning_curves(factories, Xtr, ytr, Xva, yva, sizes=(1000, 3000, 10000, 30000, None)):
    rng = np.random.default_rng(C.SEED)
    perm = rng.permutation(len(ytr))
    rows = []
    for n in sizes:
        idx = perm if n is None else perm[:n]
        idx = np.sort(idx)
        Xs, ys = Xtr.iloc[idx], ytr[idx]
        for name, f in factories.items():
            m = f().fit(Xs, ys)
            rows.append({"model": name, "n_train": len(idx),
                         "train_auc": roc_auc_score(ys, score_of(m, Xs)),
                         "val_auc": roc_auc_score(yva, score_of(m, Xva))})
    return pd.DataFrame(rows)


def validation_curve_cart(Xtr, ytr, Xva, yva, depths=(1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, None)):
    rows = []
    for d in depths:
        m = make_cart(max_depth=d).fit(Xtr, ytr)
        rows.append({"max_depth": "None" if d is None else d,
                     "train_auc": roc_auc_score(ytr, score_of(m, Xtr)),
                     "val_auc": roc_auc_score(yva, score_of(m, Xva)),
                     "n_leaves": int(m[-1].get_n_leaves())})
    return pd.DataFrame(rows)


def validation_curve_logreg(Xtr, ytr, Xva, yva, Cs=(1e-3, 1e-2, 1e-1, 1, 10, 100)):
    rows = []
    for c in Cs:
        m = make_logreg(C_=c).fit(Xtr, ytr)
        rows.append({"C": c, "train_auc": roc_auc_score(ytr, score_of(m, Xtr)),
                     "val_auc": roc_auc_score(yva, score_of(m, Xva))})
    return pd.DataFrame(rows)


def bias_variance(factories, Xtr, ytr, Xva, yva, n_sub=15000, rounds=12, n_eval=8000):
    """Decomposição empírica sobre conjuntos de treino distintos D_1..D_R (subamostras de tamanho
    n_sub sem reposição do treino). Para a perda quadrática da probabilidade (Brier):
        E_D[(p_D(x) - y)^2] = (p̄(x) - y)^2  +  Var_D[p_D(x)]
    em que o 1º termo agrega viés^2 + ruído irredutível. Para a perda 0-1 usa-se a
    decomposição de Domingos (predição principal = moda das R predições)."""
    rng = np.random.default_rng(C.SEED)
    ev = np.sort(rng.choice(len(yva), n_eval, replace=False))
    Xe, ye = Xva.iloc[ev], yva[ev]
    subsets = [np.sort(rng.choice(len(ytr), n_sub, replace=False)) for _ in range(rounds)]
    rows = []
    for name, f in factories.items():
        P = np.empty((rounds, len(ye)))
        T = None  # predições de UMA árvore componente (para estimar σ² e ρ do ensemble)
        aucs, M = [], None
        for r, idx in enumerate(subsets):
            m = f().fit(Xtr.iloc[idx], ytr[idx])
            P[r] = score_of(m, Xe)
            aucs.append(roc_auc_score(ye, P[r]))
            est = m[-1]
            if isinstance(getattr(est, "estimators_", None), list) and hasattr(est, "n_estimators") \
                    and name in ("bagging", "random_forest"):
                T = np.empty_like(P) if T is None else T
                Xt = m[:-1].transform(Xe)
                feats = getattr(est, "estimators_features_", None)
                Xi = Xt if feats is None else Xt[:, feats[0]]
                T[r] = est.estimators_[0].predict_proba(Xi)[:, 1]
                M = len(est.estimators_)
        pbar = P.mean(0)
        brier = ((P - ye) ** 2).mean()
        var = P.var(0).mean()
        preds = (P >= 0.5).astype(int)
        main = (preds.mean(0) >= 0.5).astype(int)
        extra = {}
        if T is not None:
            s2 = T.var(0).mean()  # σ²: variância de uma árvore componente entre treinos
            # Var(média) = ρσ² + (1-ρ)σ²/M  =>  ρ = (V - σ²/M) / (σ²(1 - 1/M))
            extra = {"tree_sigma2": s2, "M": M,
                     "rho_hat": (var - s2 / M) / (s2 * (1 - 1 / M))}
        rows.append({"model": name, **extra,
                     "brier_expected": brier, "bias2_plus_noise": ((pbar - ye) ** 2).mean(),
                     "variance": var, "var_share": var / brier,
                     "err01_expected": (preds != ye).mean(),
                     "bias01_main_vs_y": (main != ye).mean(),
                     "var01_disagree_main": (preds != main).mean(),
                     "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs))})
    return pd.DataFrame(rows)


def sensitivity_rf(best_params, Xtr, ytr, Xva, yva, Ms=(1, 5, 10, 25, 50, 100, 200, 300),
                   depths=(2, 4, 6, 8, 12, 16, 20, None)):
    p = {k: v for k, v in best_params.items() if k != "n_estimators"}
    rows = []
    m = make_rf(n_estimators=Ms[0], warm_start=True, **p)
    for M in Ms:
        m.set_params(model__n_estimators=M)
        m.fit(Xtr, ytr)
        s = score_of(m, Xva)
        rows.append({"param": "n_estimators", "value": M, "val_auc": roc_auc_score(yva, s),
                     "val_logloss": log_loss(yva, np.clip(s, 1e-6, 1 - 1e-6))})
    del m
    p.pop("max_depth", None)
    for d in depths:
        m = make_rf(n_estimators=100, max_depth=d, **p).fit(Xtr, ytr)
        s = score_of(m, Xva)
        rows.append({"param": "max_depth", "value": "None" if d is None else d,
                     "val_auc": roc_auc_score(yva, s),
                     "val_logloss": log_loss(yva, np.clip(s, 1e-6, 1 - 1e-6))})
    return pd.DataFrame(rows)


def sensitivity_lgbm(best_params, pre, Xtr, ytr, Xva, yva, lrs=(0.3, 0.1, 0.03),
                     leaves=(2, 4, 8, 16, 32, 64, 128, 256), n_rounds=1500):
    """Curvas val-AUC/log-loss por iteração para várias taxas η, e efeito de num_leaves."""
    Xt = pre.fit(Xtr, ytr).transform(Xtr)
    Xv = pre.transform(Xva)
    base = {k: v for k, v in best_params.items() if k not in ("learning_rate", "num_leaves")}
    curves, rows = {}, []
    for lr in lrs:
        ev = {}
        m = lgb.LGBMClassifier(n_estimators=n_rounds, learning_rate=lr,
                               num_leaves=best_params.get("num_leaves", 31), subsample_freq=1,
                               random_state=C.SEED, n_jobs=C.N_JOBS, verbose=-1, **base)
        m.fit(Xt, ytr, eval_set=[(Xt, ytr), (Xv, yva)], eval_names=["train", "val"],
              eval_metric=["auc", "binary_logloss"], callbacks=[lgb.record_evaluation(ev)])
        curves[lr] = ev
    for nl in leaves:
        m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.05, num_leaves=nl,
                               subsample_freq=1, random_state=C.SEED, n_jobs=C.N_JOBS,
                               verbose=-1, **base)
        m.fit(Xt, ytr, eval_set=[(Xv, yva)], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        s = m.predict_proba(Xv)[:, 1]
        rows.append({"num_leaves": nl, "best_iteration": int(m.best_iteration_),
                     "train_auc": roc_auc_score(ytr, m.predict_proba(Xt)[:, 1]),
                     "val_auc": roc_auc_score(yva, s)})
    return curves, pd.DataFrame(rows)
