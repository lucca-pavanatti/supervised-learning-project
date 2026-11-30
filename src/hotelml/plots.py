"""Figuras do relatório (matplotlib, backend sem tela)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import config as C  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    C.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG / f"{name}.png")
    plt.close(fig)


def target_overview(df):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    m = df.groupby(df["arrival_date"].dt.to_period("M"))[C.TARGET].agg(["mean", "size"])
    ax[0].plot(m.index.to_timestamp(), m["mean"], marker=".")
    ax[0].axvline(np.datetime64(C.TRAIN_END), color="k", ls="--", lw=0.8)
    ax[0].axvline(np.datetime64(C.VAL_END), color="k", ls="--", lw=0.8)
    ax[0].set_title("Taxa de cancelamento por mês de chegada\n(linhas: cortes treino|val|teste)")
    import matplotlib.dates as mdates
    ax[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
    for k, lab in [(0, "não cancelou"), (1, "cancelou")]:
        ax[1].hist(np.log1p(df.loc[df[C.TARGET] == k, "lead_time"]), bins=40, alpha=0.5,
                   density=True, label=lab)
    ax[1].set_title("log(1 + lead_time) por classe")
    ax[1].legend()
    g = df.groupby("deposit_type")[C.TARGET].mean()
    ax[2].bar(g.index, g.values)
    ax[2].set_title("Taxa de cancelamento por deposit_type")
    save(fig, "01_target_overview")


def curves_roc_pr(y, scores):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, s in scores.items():
        f, t, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        ax[0].plot(f, t, lw=1, label=name)
        ax[1].plot(r, p, lw=1, label=name)
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC (teste)")
    ax[1].axhline(y.mean(), color="k", ls=":", lw=0.8)
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (teste)")
    ax[0].legend(fontsize=7)
    save(fig, "07_roc_pr_test")


def reliability(y, probs, name="08_calibration"):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [2, 1]})
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    for lab, p in probs.items():
        fr, mp = calibration_curve(y, p, n_bins=12, strategy="quantile")
        ax[0].plot(mp, fr, marker=".", lw=1, label=lab)
        ax[1].hist(p, bins=30, histtype="step", label=lab)
    ax[0].set(xlabel="probabilidade prevista", ylabel="frequência observada",
              title="Diagrama de confiabilidade (teste)")
    ax[1].set(title="Distribuição das probabilidades")
    ax[0].legend(fontsize=7)
    save(fig, name)


def learning(lc, vc_cart, vc_lr):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for name, g in lc.groupby("model"):
        l, = ax[0].plot(g["n_train"], g["val_auc"], marker="o", label=f"{name} (val)")
        ax[0].plot(g["n_train"], g["train_auc"], ls="--", color=l.get_color(), lw=0.8)
    ax[0].set(xscale="log", xlabel="N de treino", ylabel="ROC-AUC",
              title="Curvas de aprendizado (tracejado = treino)")
    ax[0].legend(fontsize=7)
    x = np.arange(len(vc_cart))
    ax[1].plot(x, vc_cart["train_auc"], label="treino")
    ax[1].plot(x, vc_cart["val_auc"], label="validação")
    ax[1].set_xticks(x, vc_cart["max_depth"].astype(str), rotation=45)
    ax[1].set(xlabel="max_depth", title="CART: curva de validação")
    ax[1].legend()
    ax[2].plot(vc_lr["C"], vc_lr["train_auc"], label="treino")
    ax[2].plot(vc_lr["C"], vc_lr["val_auc"], label="validação")
    ax[2].set(xscale="log", xlabel="C (= 1/λ)", title="Regressão logística L2: curva de validação")
    ax[2].legend()
    save(fig, "03_learning_validation")


def bias_variance_bar(bv):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    x = np.arange(len(bv))
    ax[0].bar(x, bv["bias2_plus_noise"], label="viés² + ruído")
    ax[0].bar(x, bv["variance"], bottom=bv["bias2_plus_noise"], label="variância")
    ax[0].set_xticks(x, bv["model"], rotation=30, ha="right")
    ax[0].set(title="Decomposição do Brier esperado", ylabel="Brier")
    ax[0].legend()
    ax[1].bar(x, bv["variance"])
    ax[1].set_xticks(x, bv["model"], rotation=30, ha="right")
    ax[1].set(title="Termo de variância Var_D[p̂(x)]")
    save(fig, "04_bias_variance")


def sensitivity(rf_sens, lgb_curves, lgb_leaves):
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.3))
    a = rf_sens[rf_sens["param"] == "n_estimators"]
    ax[0].plot(a["value"].astype(int), a["val_auc"], marker="o")
    ax[0].set(xscale="log", xlabel="M (árvores)", ylabel="val ROC-AUC", title="RF: número de árvores")
    b = rf_sens[rf_sens["param"] == "max_depth"]
    ax[1].plot(b["value"].astype(str), b["val_auc"], marker="o")
    ax[1].set(xlabel="max_depth", title="RF: profundidade (M=100)")
    for lr, ev in lgb_curves.items():
        l, = ax[2].plot(ev["val"]["binary_logloss"], lw=1, label=f"η={lr} val")
        ax[2].plot(ev["train"]["binary_logloss"], lw=0.7, ls="--", color=l.get_color())
    ax[2].set(xscale="log", xlabel="iteração m", ylabel="log-loss",
              title="LightGBM: taxa de aprendizado\n(tracejado = treino)")
    ax[2].legend(fontsize=7)
    ax[3].plot(lgb_leaves["num_leaves"], lgb_leaves["train_auc"], marker="o", label="treino")
    ax[3].plot(lgb_leaves["num_leaves"], lgb_leaves["val_auc"], marker="o", label="validação")
    ax[3].set(xscale="log", xlabel="num_leaves", title="LightGBM: complexidade da árvore base")
    ax[3].legend()
    save(fig, "05_ensemble_sensitivity")


def cost_curves(curves, t_star):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for lab, (g, c) in curves.items():
        ax.plot(g, c, label=lab)
    ax.axvline(0.5, color="gray", ls=":", label="t = 0,5")
    ax.axvline(t_star, color="k", ls="--", label=f"t* Bayes = {t_star:.3f}")
    ax.set(xlabel="limiar t", ylabel="custo esperado por reserva",
           title=f"Risco empírico (c_FP={C.COST_FP}, c_FN={C.COST_FN})")
    ax.legend(fontsize=7)
    save(fig, "09_cost_curves")


def importances(tab, name="10_importances"):
    panels = [("mdi_rf", "MDI — Random Forest"), ("mda_rf", "MDA (ΔAUC) — Random Forest"),
              ("mdi_lgbm", "MDI (ganho) — LightGBM"), ("mda_lgbm", "MDA (ΔAUC) — LightGBM"),
              ("abs_beta_lr", "|β| máx. — Logística L2")]
    fig, ax = plt.subplots(1, len(panels), figsize=(17, 5), sharey=True)
    order = tab.sort_values("mda_lgbm").index
    for a, (col, title) in zip(ax, panels):
        a.barh(order, tab.loc[order, col])
        a.set_title(title, fontsize=8)
    save(fig, name)


def pdp_plot(items):
    fig, ax = plt.subplots(1, len(items), figsize=(5 * len(items), 3.3))
    ax = np.atleast_1d(ax)
    for a, (feat, grid, avg, cat) in zip(ax, items):
        if cat:
            a.bar([str(g) for g in grid], avg)
            a.tick_params(axis="x", rotation=30)
        else:
            a.plot(grid, avg)
        a.set(xlabel=feat, ylabel="P(cancelar) parcial", title=f"PDP — {feat}")
    save(fig, "11_pdp")
