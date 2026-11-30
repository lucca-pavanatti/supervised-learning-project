"""Interpretabilidade pós-ajuste: MDI x MDA (permutação), PDP e coeficientes lineares."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance

from . import config as C
from .data import CATEGORICAL, FEATURES, NUMERIC


def mdi(tree_pipe):
    """Importância por impureza (soma do ganho de impureza ponderado), normalizada."""
    est = tree_pipe[-1]
    if hasattr(est, "booster_"):  # LightGBM: ganho total de split
        imp = est.booster_.feature_importance(importance_type="gain").astype(float)
    else:
        imp = est.feature_importances_
    names = list(tree_pipe[:-1].get_feature_names_out())
    s = pd.Series(imp, index=names)
    return (s / s.sum()).reindex(FEATURES)


def mda(pipe, X, y, n_repeats=5):
    """Importância por permutação das colunas BRUTAS (o pipeline inteiro é reavaliado), em
    queda de ROC-AUC fora da amostra."""
    r = permutation_importance(pipe, X, y, scoring="roc_auc", n_repeats=n_repeats,
                               random_state=C.SEED, n_jobs=1)
    return pd.DataFrame({"mda_mean": r.importances_mean, "mda_sd": r.importances_std},
                        index=X.columns).reindex(FEATURES)


def linear_coefs(lr_pipe):
    """Coeficientes β do GLM regularizado (atributos padronizados / dummies). Agrega por
    atributo original pelo maior |β| entre as dummies e guarda o sinal do numérico."""
    names = lr_pipe[:-1].get_feature_names_out()
    beta = lr_pipe[-1].coef_.ravel()
    full = pd.DataFrame({"term": names, "beta": beta})

    def orig(term):
        if term in NUMERIC:
            return term
        for c in CATEGORICAL:
            if term.startswith(c + "_"):
                return c
        return term

    full["feature"] = full["term"].map(orig)
    agg = full.assign(abs_beta=full["beta"].abs()).groupby("feature")["abs_beta"].max()
    return full, agg.reindex(FEATURES)


def pdp(pipe, X, feature, grid_resolution=40, categorical=False):
    kw = {"categorical_features": [feature]} if categorical else {}
    if not categorical:  # o sklearn recusa PDP em colunas inteiras (arredondamento implícito)
        X = X.copy()
        X[feature] = X[feature].astype(float)
    r = partial_dependence(pipe, X, [feature], grid_resolution=grid_resolution,
                           kind="average", response_method="predict_proba", **kw)
    return np.asarray(r["grid_values"][0]), np.asarray(r["average"][0])
