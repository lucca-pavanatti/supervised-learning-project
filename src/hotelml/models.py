"""Famílias de modelos, espaços de busca e rotina de tuning em validação temporal fixa."""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import linear_preprocessor, tree_preprocessor

SVM_TRAIN_SIZE = 15_000  # SVC kernel é O(n^2)-O(n^3): treinado em subamostra estratificada


def _pipe(pre, est):
    return Pipeline([("pre", pre), ("model", est)])


def score_of(model, X):
    """Escore contínuo: probabilidade quando existe, senão margem (SVM)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# ---------------------------------------------------------------- fábricas
def make_dummy():
    return DummyClassifier(strategy="prior")


def make_logreg_naive():
    return _pipe(linear_preprocessor(), LogisticRegression(max_iter=3000))


def make_logreg(C_=1.0, l1_ratio=0.0):
    solver = "lbfgs" if l1_ratio == 0 else "saga"
    return _pipe(linear_preprocessor(),
                 LogisticRegression(C=C_, l1_ratio=l1_ratio, solver=solver, max_iter=5000,
                                    tol=1e-3, random_state=C.SEED))


def make_cart(**kw):
    return _pipe(tree_preprocessor(), DecisionTreeClassifier(random_state=C.SEED, **kw))


def make_svm(C_=1.0, gamma="scale"):
    return _pipe(linear_preprocessor(), SVC(C=C_, gamma=gamma, kernel="rbf", cache_size=300,
                                            random_state=C.SEED))


def make_bagging(n_estimators=100, min_samples_leaf=2, max_samples=1.0):
    base = DecisionTreeClassifier(min_samples_leaf=min_samples_leaf, random_state=C.SEED)
    return _pipe(tree_preprocessor(), BaggingClassifier(
        estimator=base, n_estimators=n_estimators, max_samples=max_samples,
        n_jobs=C.N_JOBS, random_state=C.SEED))


def make_rf(n_estimators=200, **kw):
    return _pipe(tree_preprocessor(), RandomForestClassifier(
        n_estimators=n_estimators, n_jobs=C.N_JOBS, random_state=C.SEED, **kw))


def make_adaboost(depth=2, n_estimators=300, learning_rate=0.5):
    return _pipe(tree_preprocessor(), AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=depth, random_state=C.SEED),
        n_estimators=n_estimators, learning_rate=learning_rate, random_state=C.SEED))


def make_lgbm(**kw):
    params = dict(n_estimators=3000, learning_rate=0.05, num_leaves=63, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, random_state=C.SEED,
                  n_jobs=C.N_JOBS, verbose=-1)
    params.update(kw)
    return _pipe(tree_preprocessor(), lgb.LGBMClassifier(**params))


# ---------------------------------------------------------------- espaços de busca
SPACES = {
    "logreg_l2": (lambda p: make_logreg(C_=p["C"], l1_ratio=0.0),
                  {"C": loguniform(1e-3, 1e2)}, 12),
    "logreg_l1": (lambda p: make_logreg(C_=p["C"], l1_ratio=1.0),
                  {"C": loguniform(1e-3, 1e1)}, 5),
    "cart": (lambda p: make_cart(**p),
             {"max_depth": [4, 6, 8, 10, 12, 15, 20, None],
              "min_samples_leaf": randint(1, 200),
              "ccp_alpha": loguniform(1e-6, 1e-3),
              "criterion": ["gini", "entropy"]}, 30),
    "svm_rbf": (lambda p: make_svm(C_=p["C"], gamma=p["gamma"]),
                {"C": [0.3, 1, 3, 10], "gamma": ["scale", 0.003, 0.01, 0.03]}, 8),
    "bagging": (lambda p: make_bagging(**p),
                {"n_estimators": [100], "min_samples_leaf": [1, 2, 5],
                 "max_samples": [0.5, 1.0]}, 4),
    "random_forest": (lambda p: make_rf(**p),
                      {"n_estimators": [200], "max_features": ["sqrt", 0.3, 0.5],
                       "min_samples_leaf": [2, 5, 10], "max_depth": [None, 20, 30]}, 8),
    "adaboost": (lambda p: make_adaboost(**p),
                 {"depth": [1, 2, 3], "n_estimators": [200, 400],
                  "learning_rate": [0.1, 0.5, 1.0]}, 6),
    "lightgbm": (lambda p: make_lgbm(**p),
                 {"learning_rate": [0.02, 0.05, 0.1], "num_leaves": [15, 31, 63, 127, 255],
                  "min_child_samples": randint(5, 100), "subsample": uniform(0.6, 0.4),
                  "colsample_bytree": uniform(0.5, 0.5), "reg_lambda": loguniform(1e-3, 10)},
                 16),
}


def _fit(name, model, Xtr, ytr, Xva, yva):
    if name == "lightgbm":
        Xva_t = model[:-1].fit(Xtr, ytr).transform(Xva)
        model.fit(Xtr, ytr, model__eval_set=[(Xva_t, yva)], model__eval_metric="auc",
                  model__callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model.fit(Xtr, ytr)
    return model


def svm_subsample(X, y, n=SVM_TRAIN_SIZE):
    rng = np.random.default_rng(C.SEED)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == k), int(n * (y == k).mean()),
                                     replace=False) for k in (0, 1)])
    idx.sort()
    return X.iloc[idx], y[idx]


def tune(name, Xtr, ytr, Xva, yva, log=print):
    """Random search: ajusta no treino, avalia ROC-AUC na validação temporal (holdout fixo)."""
    factory, space, n_iter = SPACES[name]
    if name == "svm_rbf":
        Xtr, ytr = svm_subsample(Xtr, ytr)
    trials, best = [], None
    for i, p in enumerate(ParameterSampler(space, n_iter=n_iter, random_state=C.SEED)):
        t0 = time.perf_counter()
        m = _fit(name, factory(p), Xtr, ytr, Xva, yva)
        auc = roc_auc_score(yva, score_of(m, Xva))
        rec = {"model": name, **{k: (v if not isinstance(v, float) else round(v, 6))
                                 for k, v in p.items()},
               "val_auc": auc, "fit_s": time.perf_counter() - t0}
        if name == "lightgbm":
            rec["best_iteration"] = int(m[-1].best_iteration_)
        trials.append(rec)
        if best is None or auc > best[0]:
            best = (auc, p, m)
        log(f"  [{name}] {i + 1}/{n_iter} auc={auc:.4f} {p}")
    return best[2], best[1], trials
