"""Pipeline completo do projeto. Uso:  uv run python src/main.py

Gera em results/: tabelas (CSV), figuras (PNG) e summary.json com todos os números do relatório.
Tudo é determinístico (SEED fixa em hotelml/config.py)."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hotelml import config as C  # noqa: E402
from hotelml import data as D  # noqa: E402
from hotelml import evaluation as E  # noqa: E402
from hotelml import experiments as X  # noqa: E402
from hotelml import interpret as I  # noqa: E402
from hotelml import models as M  # noqa: E402
from hotelml import plots as P  # noqa: E402

T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def main():
    np.random.seed(C.SEED)
    C.TAB.mkdir(parents=True, exist_ok=True)
    C.FIG.mkdir(parents=True, exist_ok=True)
    S = {}

    # ------------------------------------------------------------ 1. dados e sanidade
    raw = D.load_raw()
    S["sanity"] = D.sanity_report(raw)
    df, S["cleaning"] = D.clean(raw)
    del raw
    S["leaky_dropped"] = D.LEAKY
    S["other_dropped"] = D.DROPPED
    P.target_overview(df)
    parts = D.temporal_split(df)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = parts["train"], parts["val"], parts["test"]
    S["split"] = {k: {"n": int(len(y)), "pos_rate": float(y.mean()),
                      "start": str(df.loc[X_.index, "arrival_date"].min().date()),
                      "end": str(df.loc[X_.index, "arrival_date"].max().date())}
                  for k, (X_, y) in parts.items()}
    log(f"split: { {k: v['n'] for k, v in S['split'].items()} }")
    del df

    # ------------------------------------------------------------ 2. baselines
    val_s, test_s, is_prob, best_params, trials = {}, {}, {}, {}, []
    for name, f in [("dummy_prior", M.make_dummy), ("logreg_naive", M.make_logreg_naive)]:
        m = f().fit(Xtr, ytr)
        val_s[name], test_s[name], is_prob[name] = M.score_of(m, Xva), M.score_of(m, Xte), True
        if name == "logreg_naive":
            S["baseline_gate"] = {
                part: {"roc_auc": roc_auc_score(y_, M.score_of(m, X_)),
                       **{k: v for k, v in E.all_metrics(y_, M.score_of(m, X_)).items()
                          if k in ("accuracy", "f1")}}
                for part, (X_, y_) in parts.items()}
    log(f"baseline gate: {S['baseline_gate']}")

    # ------------------------------------------------------------ 3. tuning (treino -> val)
    keep = {}
    for name in ["logreg_l2", "logreg_l1", "cart", "svm_rbf", "bagging", "random_forest",
                 "adaboost", "lightgbm"]:
        t0 = time.perf_counter()
        m, p, tr = M.tune(name, Xtr, ytr, Xva, yva, log=log)
        trials += tr
        best_params[name] = p
        if name == "lightgbm":
            best_params[name] = {**p, "n_estimators": int(m[-1].best_iteration_)}
        t_inf = time.perf_counter()
        test_s[name] = M.score_of(m, Xte)
        S.setdefault("latency_ms_per_1k", {})[name] = (time.perf_counter() - t_inf) / len(yte) * 1e6
        val_s[name] = M.score_of(m, Xva)
        is_prob[name] = name != "svm_rbf"
        S.setdefault("tuning_seconds", {})[name] = time.perf_counter() - t0
        if name in ("logreg_l2", "logreg_l1", "cart", "random_forest", "lightgbm"):
            keep[name] = m
        else:
            del m
        gc.collect()
        log(f"{name}: best val AUC={roc_auc_score(yva, val_s[name]):.4f} params={p}")
    pd.DataFrame(trials).to_csv(C.TAB / "tuning_trials.csv", index=False)
    S["best_params"] = best_params

    # SVM: margem -> probabilidade por Platt scaling ajustado na validação
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(val_s["svm_rbf"].reshape(-1, 1), yva)
    test_s["svm_rbf_platt"] = platt.predict_proba(test_s["svm_rbf"].reshape(-1, 1))[:, 1]
    val_s["svm_rbf_platt"] = platt.predict_proba(val_s["svm_rbf"].reshape(-1, 1))[:, 1]
    is_prob["svm_rbf_platt"] = True
    S["platt"] = {"a": float(platt.coef_[0, 0]), "b": float(platt.intercept_[0])}

    # ------------------------------------------------------------ 4. campeão + calibração
    cands = [k for k in val_s if k not in ("dummy_prior", "svm_rbf")]
    champion = max(cands, key=lambda k: roc_auc_score(yva, val_s[k]))
    S["champion"] = champion
    iso = IsotonicRegression(out_of_bounds="clip").fit(val_s[champion], yva)
    test_s[f"{champion}_isotonic"] = iso.predict(test_s[champion])
    val_s[f"{champion}_isotonic"] = iso.predict(val_s[champion])
    is_prob[f"{champion}_isotonic"] = True
    log(f"campeão (val AUC): {champion}")

    # ------------------------------------------------------------ 5. tabela de teste + IC
    rows = []
    for name, s in test_s.items():
        r = {"model": name, "val_roc_auc": roc_auc_score(yva, val_s[name]),
             **E.all_metrics(yte, s, is_prob=is_prob[name])}
        if name != "dummy_prior":
            r["roc_auc_ci"] = E.bootstrap_ci(yte, s, roc_auc_score)
            r["pr_auc_ci"] = E.bootstrap_ci(yte, s, average_precision_score)
            if is_prob[name]:
                r["brier_ci"] = E.bootstrap_ci(yte, s, brier_score_loss)
            if name != champion:
                r["auc_diff_vs_champion_ci"] = E.paired_bootstrap_diff(yte, test_s[champion], s)
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(C.TAB / "test_results.csv", index=False)
    S["test_results"] = res.to_dict(orient="records")
    log("tabela de teste salva")

    P.curves_roc_pr(yte, {k: test_s[k] for k in ["logreg_naive", "logreg_l2", "cart", "svm_rbf",
                                                 "bagging", "random_forest", "adaboost",
                                                 "lightgbm"]})
    P.reliability(yte, {k: test_s[k] for k in ["logreg_l2", "cart", "random_forest", "adaboost",
                                               "lightgbm", "svm_rbf_platt",
                                               f"{champion}_isotonic"]})
    # calibração na própria validação (sem deriva temporal) para separar descalibração de shift
    P.reliability(yva, {k: val_s[k] for k in ["logreg_l2", "random_forest", "adaboost",
                                              "lightgbm"]}, name="08b_calibration_val")
    S["calibration_val"] = {k: {"ece": E.ece(yva, val_s[k]),
                                "brier": brier_score_loss(yva, val_s[k])}
                            for k in ["logreg_l2", "cart", "random_forest", "adaboost",
                                      "lightgbm"]}

    # ------------------------------------------------------------ 6. teoria de decisão
    t_star = E.bayes_threshold()
    dec, curves = [], {}
    for name in ["logreg_l2", champion, f"{champion}_isotonic"]:
        g, cv = E.cost_curve(yva, val_s[name])
        t_emp = float(g[np.argmin(cv)])
        g2, ct = E.cost_curve(yte, test_s[name])
        curves[f"{name} (teste)"] = (g2, ct)
        for lab, t in [("t=0.5", 0.5), ("t*=Bayes", t_star), ("t_val (empírico)", t_emp)]:
            pred = (test_s[name] >= t).astype(int)
            dec.append({"model": name, "rule": lab, "threshold": t,
                        "test_cost": E.expected_cost(yte, pred),
                        "pred_pos_rate": float(pred.mean()),
                        "precision": float(yte[pred == 1].mean()) if pred.any() else np.nan,
                        "recall": float(pred[yte == 1].mean())})
    dec.append({"model": "nunca prever cancelamento", "rule": "-", "threshold": 1.0,
                "test_cost": E.expected_cost(yte, np.zeros_like(yte)), "pred_pos_rate": 0.0})
    pd.DataFrame(dec).to_csv(C.TAB / "decision.csv", index=False)
    S["decision"] = {"t_star": t_star, "rows": dec}
    P.cost_curves(curves, t_star)
    # sensibilidade à razão de custos r = c_FP/c_FN
    sens = []
    p_cal = test_s[f"{champion}_isotonic"]
    for r in [0.5, 1, 1.5, 2, 3, 5]:
        t = r / (1 + r)
        cost = lambda pr: (r * np.sum((pr == 1) & (yte == 0)) + np.sum((pr == 0) & (yte == 1))) / len(yte)  # noqa: E731
        sens.append({"ratio_cfp_cfn": r, "t_star": t,
                     "cost_t05": cost((p_cal >= 0.5).astype(int)),
                     "cost_tstar": cost((p_cal >= t).astype(int))})
    pd.DataFrame(sens).to_csv(C.TAB / "decision_cost_ratio.csv", index=False)
    S["decision_cost_ratio"] = sens
    log("decisão concluída")

    # ------------------------------------------------------------ 7. diagnósticos viés-variância
    bp = best_params
    rf_p = {k: v for k, v in bp["random_forest"].items() if k != "n_estimators"}
    lgb_p = bp["lightgbm"]
    lc = X.learning_curves({
        "logreg_l2": lambda: M.make_logreg(C_=bp["logreg_l2"]["C"]),
        "cart": lambda: M.make_cart(**bp["cart"]),
        "random_forest": lambda: M.make_rf(n_estimators=100, **rf_p),
        "lightgbm": lambda: M.make_lgbm(**lgb_p)}, Xtr, ytr, Xva, yva)
    lc.to_csv(C.TAB / "learning_curves.csv", index=False)
    vc_cart = X.validation_curve_cart(Xtr, ytr, Xva, yva)
    vc_lr = X.validation_curve_logreg(Xtr, ytr, Xva, yva)
    vc_cart.to_csv(C.TAB / "validation_curve_cart.csv", index=False)
    vc_lr.to_csv(C.TAB / "validation_curve_logreg.csv", index=False)
    P.learning(lc, vc_cart, vc_lr)
    log("curvas de aprendizado/validação")

    bv = X.bias_variance({
        "logreg_l2": lambda: M.make_logreg(C_=bp["logreg_l2"]["C"]),
        "cart_deep": lambda: M.make_cart(min_samples_leaf=1),
        "cart_tuned": lambda: M.make_cart(**bp["cart"]),
        "bagging": lambda: M.make_bagging(n_estimators=50, min_samples_leaf=1),
        "random_forest": lambda: M.make_rf(n_estimators=100, **rf_p),
        "adaboost": lambda: M.make_adaboost(**bp["adaboost"]),
        "lightgbm": lambda: M.make_lgbm(**lgb_p)}, Xtr, ytr, Xva, yva)
    bv.to_csv(C.TAB / "bias_variance.csv", index=False)
    S["bias_variance"] = bv.to_dict(orient="records")
    P.bias_variance_bar(bv)
    log("decomposição viés-variância")

    rf_sens = X.sensitivity_rf(bp["random_forest"], Xtr, ytr, Xva, yva)
    rf_sens.to_csv(C.TAB / "sensitivity_rf.csv", index=False)
    gc.collect()
    lgb_curves, lgb_leaves = X.sensitivity_lgbm(
        {k: v for k, v in lgb_p.items() if k != "n_estimators"}, M.make_lgbm()[0],
        Xtr, ytr, Xva, yva)
    lgb_leaves.to_csv(C.TAB / "sensitivity_lgbm_leaves.csv", index=False)
    lr_tab = pd.DataFrame([{"eta": lr, "best_iter_val_logloss": int(np.argmin(ev["val"]["binary_logloss"]) + 1),
                            "min_val_logloss": float(np.min(ev["val"]["binary_logloss"])),
                            "final_val_logloss": float(ev["val"]["binary_logloss"][-1]),
                            "max_val_auc": float(np.max(ev["val"]["auc"])),
                            "final_train_auc": float(ev["train"]["auc"][-1])}
                           for lr, ev in lgb_curves.items()])
    lr_tab.to_csv(C.TAB / "sensitivity_lgbm_eta.csv", index=False)
    P.sensitivity(rf_sens, lgb_curves, lgb_leaves)
    S["sensitivity"] = {"rf": rf_sens.to_dict(orient="records"),
                        "lgbm_leaves": lgb_leaves.to_dict(orient="records"),
                        "lgbm_eta": lr_tab.to_dict(orient="records")}
    log("sensibilidade dos ensembles")

    # ------------------------------------------------------------ 8. interpretabilidade
    rng = np.random.default_rng(C.SEED)
    sub = np.sort(rng.choice(len(yte), 6000, replace=False))
    Xs, ys = Xte.iloc[sub], yte[sub]
    imp = pd.DataFrame({
        "mdi_rf": I.mdi(keep["random_forest"]),
        "mda_rf": I.mda(keep["random_forest"], Xs, ys, n_repeats=3)["mda_mean"],
        "mdi_lgbm": I.mdi(keep["lightgbm"]),
        "mda_lgbm": I.mda(keep["lightgbm"], Xs, ys)["mda_mean"],
        "mda_lr": I.mda(keep["logreg_l2"], Xs, ys)["mda_mean"],
    })
    full_beta, agg_beta = I.linear_coefs(keep["logreg_l2"])
    imp["abs_beta_lr"] = agg_beta
    _, agg_l1 = I.linear_coefs(keep["logreg_l1"])
    imp["abs_beta_l1"] = agg_l1
    imp["cardinality"] = [Xtr[c].nunique() for c in imp.index]
    imp.to_csv(C.TAB / "importances.csv")
    full_beta.sort_values("beta").to_csv(C.TAB / "logreg_l2_coefficients.csv", index=False)
    S["l1_zero_coefs"] = int(np.sum(keep["logreg_l1"][-1].coef_ == 0))
    S["l1_total_coefs"] = int(keep["logreg_l1"][-1].coef_.size)
    rk = imp.rank(ascending=False)
    S["rank_spearman"] = {
        "mdi_rf_vs_mda_rf": float(rk["mdi_rf"].corr(rk["mda_rf"])),
        "mdi_lgbm_vs_mda_lgbm": float(rk["mdi_lgbm"].corr(rk["mda_lgbm"])),
        "mda_lgbm_vs_beta_lr": float(rk["mda_lgbm"].corr(rk["abs_beta_lr"])),
        "mda_lgbm_vs_mda_lr": float(rk["mda_lgbm"].corr(rk["mda_lr"]))}
    P.importances(imp)
    champ_tree = "lightgbm" if champion.startswith("lightgbm") else "random_forest"
    top = imp[f"mda_{'lgbm' if champ_tree == 'lightgbm' else 'rf'}"].sort_values(ascending=False)
    top_num = [f for f in top.index if f in D.NUMERIC][:2]
    top_cat = [f for f in top.index if f in D.CATEGORICAL][:1]
    items = []
    for f in top_num + top_cat:
        cat = f in D.CATEGORICAL
        g, a = I.pdp(keep[champ_tree], Xs, f, categorical=cat)
        items.append((f, g, a, cat))
        pd.DataFrame({"grid": g, "pdp": a}).to_csv(C.TAB / f"pdp_{f}.csv", index=False)
    P.pdp_plot(items)
    S["pdp_features"] = [i[0] for i in items]
    log("interpretabilidade")

    S["runtime_s"] = time.perf_counter() - T0
    (C.RESULTS / "summary.json").write_text(json.dumps(to_jsonable(S), indent=2,
                                                       ensure_ascii=False), encoding="utf-8")
    log("fim — results/summary.json")


if __name__ == "__main__":
    main()
