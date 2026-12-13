"""Figure statiche per la tesi (matplotlib, PNG)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config as C  # noqa: E402
from . import names  # noqa: E402

# palette categoriale (ordine fisso) e colori di stato per le classi
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STATUS = {0: "#0aac23", 1: "#fbb315", 2: "#dc3c3d", 3: "#8a8a8a"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

# lingua delle etichette: le figure vengono prodotte in italiano e in inglese
LANG = "it"


def set_language(lang: str):
    global LANG
    LANG = lang


def _(it: str, en: str) -> str:
    return en if LANG == "en" else it


def class_name(c: int) -> str:
    return names.class_tag(c, LANG)


plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def completeness_heatmap(labeled: dict, path):
    """Numero di inverter che hanno inviato un record (dato grezzo), per giorno x ora."""
    fig, axes = plt.subplots(1, len(labeled), figsize=(11, 4), sharey=True)
    for ax, (p, df) in zip(np.atleast_1d(axes), labeled.items()):
        n_inv = df["SOURCE_KEY"].nunique()
        reported = ~df["RAW_MISSING"]
        m = reported.groupby([df["DATE_TIME"].dt.date, df["DATE_TIME"].dt.time]).sum().unstack()
        im = ax.imshow(m.values.T, aspect="auto", cmap="Blues", vmin=0, vmax=n_inv, origin="lower")
        ax.set_title(_(f"Impianto {p}: inverter con record presente", f"Plant {p}: inverters reporting"))
        ax.set_xlabel(_("giorno (15/05 → 17/06/2020)", "day (15/05 → 17/06/2020)"))
        ax.set_yticks(range(0, 96, 16), [f"{h:02d}:00" for h in range(0, 24, 4)])
        ax.grid(False)
    fig.colorbar(im, ax=axes, label=_("n. inverter", "no. of inverters"), shrink=0.8)
    fig.savefig(path)
    plt.close(fig)


def lag_correlation(reports: dict, path):
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, (p, rep) in enumerate(reports.items()):
        d = rep["clock_lag_correlations"]
        lags = [int(k) for k in d]
        ax.plot(lags, list(d.values()), marker="o", lw=2, ms=6, color=SERIES[i], label=_(f"Impianto {p}", f"Plant {p}"))
    ax.set_xlabel(_("sfasamento meteo rispetto a generazione (slot da 15 min)",
                    "weather lag relative to generation (15-min slots)"))
    ax.set_ylabel(_("correlazione ΣDC vs irraggiamento", "correlation ΣDC vs irradiation"))
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.legend(frameon=False)
    fig.savefig(path)
    plt.close(fig)


def peer_ratio_hist(labeled: dict, path):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.linspace(0, 1.6, 81)
    for i, (p, df) in enumerate(labeled.items()):
        r = df["R_PEER"].dropna().clip(upper=1.6)
        ax.hist(r, bins=bins, density=True, histtype="step", lw=2, color=SERIES[i],
                label=_(f"Impianto {p}", f"Plant {p}"))
    for x, t in [(C.TRIP_RATIO, _("fermo", "trip")), (C.UNDER_RATIO, _("sottoprestazione", "underperformance"))]:
        ax.axvline(x, color=MUTED, lw=0.8, ls="--")
        ax.text(x + 0.01, ax.get_ylim()[1] * 0.9, t, color=MUTED, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel(_("r_peer = DC inverter / mediana DC inverter attivi",
                    "r_peer = inverter DC / median DC of active inverters"))
    ax.set_ylabel(_("densità (log)", "density (log)"))
    ax.legend(frameon=False)
    fig.savefig(path)
    plt.close(fig)


def confusion_matrices(preds: dict, path):
    keys = [k for k in preds if k.startswith("cm_") and "_to_" in k]
    labels = [class_name(c) for c in sorted(C.CLASS_NAMES)]
    fig, axes = plt.subplots(1, len(keys), figsize=(11, 4.4))
    for idx, (ax, k) in enumerate(zip(np.atleast_1d(axes), keys)):
        cm = np.array(preds[k], dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.6 else INK)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=7)
        # le righe sono le stesse nei due pannelli: le etichette bastano a sinistra
        ax.set_yticks(range(len(labels)), labels if idx == 0 else [], fontsize=7)
        ax.set_xlabel(_("predetto", "predicted"))
        if idx == 0:
            ax.set_ylabel(_("reale", "actual"))
        ax.set_title(k.replace("cm_", "").replace("_to_", " → ") + _(" (stato a +2 h)", " (state at +2 h)"))
        ax.grid(False)
    fig.savefig(path)
    plt.close(fig)


def _label(tag: str) -> str:
    return tag.replace("P1+2_in", _("P1+P2, ultimi 7 giorni", "P1+P2, last 7 days")).replace("_to_", " → ")


def pr_curves(store: dict, path):
    keys = [k for k in store if k.startswith("pr_") and ("_to_" in k or "+" in k)]
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, k in enumerate(keys):
        r, p, prev = store[k]
        tag = k[3:]
        ax.plot(r, p, lw=2, color=SERIES[i % 4], label=f"{_label(tag)} ({_('prevalenza', 'prevalence')} {prev:.3f})")
        ax.axhline(prev, color=SERIES[i % 4], lw=0.8, ls=":")
    ax.set_xlabel(_("recall (insorgenze di guasto elettrico)", "recall (onsets of electrical faults)"))
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(_("Curve precision-recall sul test (linee punteggiate = classificatore casuale)",
                   "Precision-recall curves on the test set (dotted lines = random classifier)"))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def calibration(store: dict, path):
    keys = [k for k in store if k.startswith("cal_") and ("_to_" in k or "+" in k)]
    fig, ax = plt.subplots(figsize=(5, 4))
    mx = 0.0
    for i, k in enumerate(keys):
        pm, obs = store[k]
        mx = max(mx, float(np.max(pm)), float(np.max(obs)))
        ax.plot(pm, obs, marker="o", ms=6, lw=2, color=SERIES[i % 4], label=_label(k[4:]))
    ax.plot([0, mx], [0, mx], color=MUTED, lw=1, ls="--")
    ax.set_xlabel(_("probabilità prevista di guasto elettrico (media per decile)",
                    "predicted probability of electrical fault (mean per decile)"))
    ax.set_ylabel(_("frequenza osservata", "observed frequency"))
    ax.set_title(_("Calibrazione", "Calibration"))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def model_selection(selection: dict, path):
    fig, axes = plt.subplots(1, len(selection), figsize=(6.5 * len(selection), 5), sharey=False)
    fig.subplots_adjust(wspace=0.75)
    for ax, (plant, s) in zip(np.atleast_1d(axes), selection.items()):
        items = sorted(s["classifier_validation"].items(), key=lambda kv: np.nan_to_num(kv[1]["AP_mean"] or 0))
        cands = [k for k, _ in items]
        vals = [np.nan_to_num(v["AP_mean"] or 0) for _, v in items]
        colors = [SERIES[1] if n == s["classifier_selected"] else
                  (MUTED if n.startswith("euristica") or n.startswith("logistica") else SERIES[0]) for n in cands]
        ax.barh(range(len(cands)), vals, color=colors, height=0.7)
        ax.axvline(s["validation_onset_prevalence"], color=MUTED, ls=":", lw=1)
        ax.set_yticks(range(len(cands)), [names.model_label(n, LANG) for n in cands], fontsize=7)
        ax.set_xlabel(_("AP media sulle due finestre di validazione (linea = prevalenza)",
                        "mean AP over the two validation windows (line = prevalence)"))
        ax.set_title(_(f"{plant}: selezione del classificatore", f"{plant}: classifier selection"))
        ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def sensitivity(rows: list, path):
    import pandas as pd
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (sc, g) in zip(axes, d.groupby("scenario")):
        piv = g.pivot(index="under_ratio", columns="horizon_min", values="lift")
        ax.imshow(piv.values, cmap="Blues", aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if piv.values[i, j] > (np.nanmin(piv.values) + np.nanmax(piv.values)) / 2 else INK)
        ax.set_xticks(range(piv.shape[1]), [f"{c} min" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), piv.index)
        ax.set_xlabel(_("orizzonte di previsione", "forecast horizon"))
        ax.set_ylabel(_("soglia sottoprestazione", "underperformance threshold"))
        ax.set_title(f"{sc.replace('_to_', ' → ')}: " + _("lift AP / prevalenza", "lift AP / prevalence"))
        ax.grid(False)
    fig.savefig(path)
    plt.close(fig)


def example_timeline(feat, model, path, title: str, max_days: int = 3):
    """Un inverter con molti eventi: r_peer, etichette e rischio previsto."""
    thr = model.threshold
    day = feat[feat["LABEL"] >= 0]
    starts = day[(day["LABEL"].isin([1, 2])) & (day.groupby("SOURCE_KEY")["LABEL"].shift(1) == 0)]
    if starts.empty:
        return
    inv = starts["SOURCE_KEY"].value_counts().index[0]
    d0 = starts[starts["SOURCE_KEY"] == inv]["DATE_TIME"].dt.normalize().value_counts().index[0]
    sel = feat[(feat["SOURCE_KEY"] == inv) & (feat["DATE_TIME"] >= d0 - pd_days(1))
               & (feat["DATE_TIME"] < d0 + pd_days(max_days - 1))].copy()
    sel = sel[sel["IRRADIATION"].fillna(0) > 0.02]
    p = model.predict_proba(sel)
    risk = np.where(sel["STATE"] == 0, p[:, 1] + p[:, 2], np.nan)
    x = np.arange(len(sel))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1.3]})
    a1.plot(x, sel["R_PEER"].clip(upper=1.6), color=SERIES[0], lw=2, label="r_peer")
    for c, col in [(1, STATUS[1]), (2, STATUS[2]), (3, STATUS[3])]:
        m = (sel["LABEL"] == c).values
        a1.scatter(x[m], np.full(m.sum(), -0.08), s=10, color=col, marker="s", label=class_name(c))
    a1.axhline(C.UNDER_RATIO, color=MUTED, lw=0.8, ls="--")
    a1.set_ylabel("r_peer")
    a1.set_title(f"Inverter {inv}: {title}", loc="left", fontsize=10)
    a1.legend(frameon=False, fontsize=7, ncol=4, loc="lower right", bbox_to_anchor=(1, 1.08))
    a2.plot(x, risk, color=SERIES[1], lw=2, label=_("P(guasto elettrico entro 2 h)", "P(electrical fault within 2 h)"))
    a2.axhline(thr, color=MUTED, lw=1, ls="--", label=_(f"soglia {thr:.2f}", f"threshold {thr:.2f}"))
    a2.set_ylabel(_("rischio", "risk"))
    a2.legend(frameon=False, fontsize=7)
    ticks = np.unique(sel["DATE_TIME"].dt.normalize(), return_index=True)[1]
    a2.set_xticks(ticks, [str(sel["DATE_TIME"].iloc[i].date()) for i in ticks])
    a2.set_xlabel(_("istanti diurni consecutivi (le notti sono omesse)", "consecutive daytime slots (nights omitted)"))
    fig.savefig(path)
    plt.close(fig)


def feature_ablation(selection: dict, path):
    """AP per finestra di validazione con e senza i gruppi di feature di ricorrenza."""
    fig, axes = plt.subplots(1, len(selection), figsize=(5 * len(selection), 3.6), sharey=False)
    for ax, (plant, s) in zip(np.atleast_1d(axes), selection.items()):
        ab = s["feature_ablation"]
        groups = list(ab)
        n_folds = len(ab["base"]["AP_folds"])
        w = 0.8 / n_folds
        for f in range(n_folds):
            vals = [np.nan_to_num(ab[n]["AP_folds"][f] or 0) for n in groups]
            ax.bar(np.arange(len(groups)) + (f - (n_folds - 1) / 2) * w, vals, width=w * 0.92,
                   color=SERIES[f], label=_(f"finestra {f + 1}", f"window {f + 1}"))
        ticks = [names.group_label(n, LANG) + (_(" (scelto)", " (selected)") if n == s["feature_set_selected"] else "")
                 for n in groups]
        ax.set_xticks(range(len(groups)), ticks, rotation=25, ha="right", fontsize=7)
        for lab, n in zip(ax.get_xticklabels(), groups):
            if n == s["feature_set_selected"]:
                lab.set_fontweight("bold")
                lab.set_color(INK)
        ax.set_ylabel(_("AP insorgenza", "onset AP"))
        ax.set_title(_(f"{plant}: gruppi di feature", f"{plant}: feature groups"))
        ax.set_ylim(top=ax.get_ylim()[1] * 1.18)  # spazio per la legenda sopra le barre
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
        ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def pd_days(n):
    import pandas as pd
    return pd.Timedelta(days=n)
