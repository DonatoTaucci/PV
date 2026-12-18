"""Benchmark esteso dei modelli di insorgenza (stesso protocollo del modello principale).

    python scripts/benchmark_models.py          # circa 12 minuti su 2 core

Per ogni famiglia di modelli si sceglie la configurazione con l'AP media più alta sulle due
finestre di validazione, poi calibrazione di Platt e soglia F1 sulle predizioni fuori campione,
come in scripts/run_experiments.py. Gemello digitale e feature sono quelli scelti per lo scenario
(results/metrics.json), così cambia solo il modello. Famiglie:

* supervisionate: regressione logistica, Random Forest, Extra Trees, LightGBM (già nel modello
  principale) e in più CatBoost e XGBoost;
* non supervisionate, addestrate solo su istanti NORMALI senza usare il target:
  Isolation Forest sulle stesse feature e un autoencoder LSTM sulle ultime 4 osservazioni
  (1 ora) di ogni inverter; il punteggio è l'anomalia (errore di ricostruzione).

Risultati in results/benchmark.json e results/figures/(en/)fig11_benchmark_modelli.png; per i modelli
    scelti, differenza di AP rispetto agli Extra Trees sul test P1+P2 con bootstrap appaiato per giorni.
Il modello finale e results/metrics.json non vengono toccati.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_experiments as RE  # noqa: E402
from pv_fault import config as C  # noqa: E402
from pv_fault.evaluation import best_f1_threshold, binary_at_threshold, day_block_bootstrap, event_metrics  # noqa: E402
from pv_fault.models import calibrate, classifier_candidates, fit_calibration, fit_twin  # noqa: E402
from pv_fault.pipeline import build_features, day_split, in_period, label_and_normalize  # noqa: E402
from pv_fault.data_cleaning import load_clean_plant  # noqa: E402

EL = (1, 2)
SEQ_LEN = 4  # autoencoder: ultime 4 osservazioni (1 ora)


# ---------------------------------------------------------------------------
# Modelli: interfaccia comune  fit(feat, mask, features) / score(feat) -> rischio in [0, 1]
# ---------------------------------------------------------------------------
class _LabelWrapped:
    """Classificatore multiclasse con etichette ricodificate 0..K-1 (XGBoost lo richiede)."""

    def __init__(self, make):
        self.make = make

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        idx = np.searchsorted(self.classes_, y)
        self.m = self.make(len(self.classes_))
        self.m.fit(X, idx)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


def gb_candidates() -> dict:
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier

    def cat(depth, weights):
        return lambda: _LabelWrapped(lambda k: CatBoostClassifier(
            loss_function="MultiClass" if k > 2 else "Logloss", iterations=400, learning_rate=0.05,
            depth=depth, l2_leaf_reg=3.0, auto_class_weights=weights, random_seed=C.RANDOM_STATE,
            thread_count=2, verbose=False, allow_writing_files=False))

    def xgb(depth, mcw):
        return lambda: _LabelWrapped(lambda k: XGBClassifier(
            objective="multi:softprob" if k > 2 else "binary:logistic", n_estimators=400,
            learning_rate=0.05, max_depth=depth, min_child_weight=mcw, subsample=0.8,
            colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist", n_jobs=2,
            random_state=C.RANDOM_STATE, verbosity=0))

    c = {}
    for d in (4, 6):
        c[f"catboost_d{d}"] = cat(d, None)
        c[f"catboost_d{d}_bil"] = cat(d, "Balanced")
    for d in (3, 6):
        for w in (1, 20):
            c[f"xgboost_d{d}_mcw{w}"] = xgb(d, w)
    return c


ALL_SUPERVISED = {**classifier_candidates()}


def supervised_factory(name):
    if name not in ALL_SUPERVISED:
        ALL_SUPERVISED.update(gb_candidates())
    return ALL_SUPERVISED[name]


class Supervised:
    def __init__(self, name):
        self.name = name

    def fit(self, feat, mask, features):
        s = RE.samples_of(feat, mask)
        s = s[s["STATE"] == 0]
        self.features = features
        self.clf = supervised_factory(self.name)()
        self.clf.fit(s[features], s["TARGET"].astype(int).values)
        self.classes_ = np.asarray(self.clf.classes_).astype(int)
        return self

    def score(self, feat):
        p = self.clf.predict_proba(feat[self.features])
        out = np.zeros((len(feat), 4))
        out[:, self.classes_] = p
        return out[:, 1] + out[:, 2]


def _ecdf(train_scores):
    ref = np.sort(train_scores[np.isfinite(train_scores)])
    return lambda s: np.clip((np.searchsorted(ref, s, side="right") + 0.5) / (len(ref) + 1), 1e-4, 1 - 1e-4)


class IForest:
    """Isolation Forest sugli istanti normali: rischio = rango dell'anomalia rispetto al train."""

    def __init__(self, max_features):
        self.max_features = max_features

    def fit(self, feat, mask, features):
        s = RE.samples_of(feat, mask)
        s = s[s["STATE"] == 0]
        self.features = features
        self.imp = SimpleImputer(strategy="median").fit(s[features])
        X = self.imp.transform(s[features])
        self.m = IsolationForest(n_estimators=300, max_samples=512, max_features=self.max_features,
                                 random_state=C.RANDOM_STATE, n_jobs=2).fit(X)
        self.cdf = _ecdf(-self.m.score_samples(X))
        return self

    def score(self, feat):
        return self.cdf(-self.m.score_samples(self.imp.transform(feat[self.features])))


class LSTMAutoencoder:
    """Autoencoder LSTM sulle ultime SEQ_LEN osservazioni dello stesso inverter.

    Addestrato solo su finestre interamente NORMALI e consecutive (passo 15 min);
    rischio = rango dell'errore di ricostruzione rispetto al train."""

    def __init__(self, hidden):
        self.hidden = hidden

    def _windows(self, feat):
        X = self.scaler.transform(self.imp.transform(feat[self.features])).astype(np.float32)
        X = np.nan_to_num(X)
        order = np.lexsort((feat["DATE_TIME"].values, feat["SOURCE_KEY"].values))
        t = feat["DATE_TIME"].values[order]
        inv = feat["SOURCE_KEY"].values[order]
        Xo = X[order]
        n, L = len(feat), SEQ_LEN
        ok = np.zeros(n, dtype=bool)
        idx = np.full((n, L), -1)
        step = np.timedelta64(15, "m")
        for k in range(L - 1, n):
            j0 = k - L + 1
            if inv[j0] == inv[k] and (t[k] - t[j0]) == step * (L - 1):
                ok[k] = True
                idx[k] = np.arange(j0, k + 1)
        win = np.zeros((n, L, X.shape[1]), dtype=np.float32)
        win[ok] = Xo[idx[ok]]
        back = np.empty(n, dtype=int)
        back[order] = np.arange(n)
        return win[back], ok[back]

    def fit(self, feat, mask, features):
        import torch
        torch.manual_seed(C.RANDOM_STATE)
        torch.set_num_threads(2)
        self.features = features
        base = feat[mask & (feat["LABEL"] >= 0)]
        self.imp = SimpleImputer(strategy="median").fit(base[features])
        self.scaler = StandardScaler().fit(self.imp.transform(base[features]))
        w, ok = self._windows(base)
        normal = base["STATE"].values == 0
        # finestra interamente normale: lo stato degli ultimi SEQ_LEN istanti dello stesso inverter
        st = base.sort_values(["SOURCE_KEY", "DATE_TIME"])["STATE"]
        roll = (st.groupby(base.sort_values(["SOURCE_KEY", "DATE_TIME"])["SOURCE_KEY"])
                .transform(lambda x: x.rolling(SEQ_LEN, min_periods=SEQ_LEN).max())).reindex(base.index)
        keep = ok & normal & (roll.values == 0)
        data = torch.from_numpy(w[keep])
        nf = data.shape[2]

        class AE(torch.nn.Module):
            def __init__(s, h):
                super().__init__()
                s.enc = torch.nn.LSTM(nf, h, batch_first=True)
                s.dec = torch.nn.LSTM(h, h, batch_first=True)
                s.out = torch.nn.Linear(h, nf)

            def forward(s, x):
                _, (hN, _) = s.enc(x)
                z = hN[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
                y, _ = s.dec(z)
                return s.out(y)

        self.net = AE(self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(C.RANDOM_STATE)
        for _ in range(12):
            perm = torch.randperm(len(data), generator=g)
            for b in range(0, len(data), 512):
                xb = data[perm[b:b + 512]]
                opt.zero_grad()
                loss = ((self.net(xb) - xb) ** 2).mean()
                loss.backward()
                opt.step()
        self.cdf = _ecdf(self._err(data.numpy()))
        return self

    def _err(self, w):
        import torch
        with torch.no_grad():
            out = []
            for b in range(0, len(w), 4096):
                xb = torch.from_numpy(w[b:b + 4096])
                out.append(((self.net(xb) - xb) ** 2).mean(dim=(1, 2)).numpy())
        return np.concatenate(out) if out else np.array([])

    def score(self, feat):
        day = (feat["LABEL"] >= 0).values
        sub = feat[day]
        w, ok = self._windows(sub)
        e = np.full(len(sub), np.nan)
        e[ok] = self._err(w[ok])
        fill = np.nanmedian(e) if ok.any() else 0.0
        r = np.full(len(feat), 0.5)
        r[day] = self.cdf(np.nan_to_num(e, nan=fill))
        return r


FAMILIES = {
    "Regressione logistica": {n: (lambda n=n: Supervised(n)) for n in ("logistica_C0.1", "logistica_C1")},
    "Random Forest": {n: (lambda n=n: Supervised(n)) for n in
                      ("random_forest_leaf20", "random_forest_leaf50", "random_forest_leaf100",
                       "random_forest_leaf50_bil")},
    "Extra Trees": {n: (lambda n=n: Supervised(n)) for n in
                    ("extra_trees_leaf10", "extra_trees_leaf20", "extra_trees_leaf50",
                     "extra_trees_leaf20_bil", "extra_trees_leaf50_bil")},
    "LightGBM": {n: (lambda n=n: Supervised(n)) for n in
                 [f"lightgbm_l{a}_m{b}" for a in (7, 15, 31) for b in (50, 200)]},
    "CatBoost": {n: (lambda n=n: Supervised(n)) for n in
                 ("catboost_d4", "catboost_d4_bil", "catboost_d6", "catboost_d6_bil")},
    "XGBoost": {n: (lambda n=n: Supervised(n)) for n in
                [f"xgboost_d{d}_mcw{w}" for d in (3, 6) for w in (1, 20)]},
    "Isolation Forest": {"isolation_forest_mf1.0": lambda: IForest(1.0),
                         "isolation_forest_mf0.5": lambda: IForest(0.5)},
    "LSTM Autoencoder": {"lstm_ae_h16": lambda: LSTMAutoencoder(16),
                         "lstm_ae_h32": lambda: LSTMAutoencoder(32)},
}
UNSUPERVISED = {"Isolation Forest", "LSTM Autoencoder"}


# ---------------------------------------------------------------------------
def onset(feat, mask, score):
    s = RE.samples_of(feat, mask)
    on = s["IS_ONSET_CANDIDATE"].values
    pos = feat.index.get_indexer(s.index[on])
    yb = s["TARGET"].isin(EL).values[on]
    return s, on, yb, score[pos]


def evaluate_score(feat, mask, score, thr):
    s, on, yb, sc = onset(feat, mask, score)
    ap = RE.safe_ap(yb, sc)
    res = {"AP": RE.r4(ap), "prevalence": round(float(yb.mean()), 4), "n_positive": int(yb.sum()),
           "lift": round(ap / yb.mean(), 2) if yb.any() and np.isfinite(ap) else None}
    heur = (1 - s["R_PEER_MEAN_1H"].fillna(1)).values[on]
    res["heuristic_AP"] = RE.r4(RE.safe_ap(yb, heur))
    days_on = s["DATE_TIME"].dt.date.values[on]
    res["CI95_AP"] = day_block_bootstrap(days_on, lambda i: RE.safe_ap(yb[i], sc[i]))
    res["at_threshold"] = binary_at_threshold(yb, sc, thr)
    q = np.quantile(sc, 1 - C.ALARM_BUDGET) if len(sc) else 1.0
    full = feat[mask].copy()
    for key, cut in [("events_at_threshold", thr), ("events_at_budget", q)]:
        full["ALARM"] = False
        full.loc[s.index[on][sc >= cut], "ALARM"] = True
        res[key] = event_metrics(full)
    return res


def main():
    t0 = time.time()
    M = json.loads((C.RESULTS_DIR / "metrics.json").read_text())
    labeled = {p: label_and_normalize(load_clean_plant(p)[0]) for p in C.PLANTS}
    days = sorted(labeled[1]["DATE_TIME"].dt.normalize().unique())
    sp = day_split(labeled[1])
    groups = {"P1": [labeled[1]], "P2": [labeled[2]], "P1+2": [labeled[1], labeled[2]]}
    folds = [((days[0], days[a]), (days[a], days[b])) for a, b in C.CV_FOLDS]
    out = {"protocol": "stesso split, stesse feature e stesso gemello del modello principale per ogni scenario; "
                       "configurazione per famiglia scelta per AP media sulle due finestre di validazione; "
                       "calibrazione di Platt e soglia F1 sulle predizioni fuori campione",
           "seq_len_autoencoder": SEQ_LEN, "validation": {}, "test": {}, "cross_plant": {}}
    chosen = {}

    for g, labs in groups.items():
        sel = M["selection"][g]
        twin_kind, features = sel["twin_selected"], sel["features"]
        fold_feats = []
        for tr_p, va_p in folds:
            twin = fit_twin(RE.rows_in(labs, tr_p), twin_kind)
            feat = RE.features_of(labs, twin).reset_index(drop=True)
            fold_feats.append((feat, in_period(feat, tr_p), in_period(feat, va_p)))
        out["validation"][g] = {}
        chosen[g] = {}
        for fam, cands in FAMILIES.items():
            res = {}
            for name, make in cands.items():
                aps, ys, scs = [], [], []
                for feat, trm, vam in fold_feats:
                    m = make().fit(feat, trm, features)
                    _, _, yb, sc = onset(feat, vam, m.score(feat))
                    aps.append(RE.safe_ap(yb, sc))
                    ys.append(yb)
                    scs.append(sc)
                res[name] = {"AP_folds": [RE.r4(a) for a in aps], "AP_mean": RE.r4(np.nanmean(aps)),
                             "_oof": (np.concatenate(ys), np.concatenate(scs))}
            best = max(res, key=lambda k: np.nan_to_num(res[k]["AP_mean"], nan=-1))
            yb, sc = res[best]["_oof"]
            cal = fit_calibration(yb, sc) if yb.any() else None
            scc = calibrate(sc, cal) if cal else sc
            thr, _ = best_f1_threshold(yb, scc) if yb.any() else (0.5, 0)
            chosen[g][fam] = {"name": best, "cal": cal, "thr": thr, "make": cands[best]}
            out["validation"][g][fam] = {"configs": {k: {kk: vv for kk, vv in v.items() if kk != "_oof"}
                                                     for k, v in res.items()},
                                         "selected": best, "AP_mean": res[best]["AP_mean"],
                                         "calibration_platt": [round(c, 4) for c in cal] if cal else None,
                                         "threshold": round(thr, 4)}
            print(f"[val] {g} {fam}: {best} AP={res[best]['AP_mean']} ({time.time() - t0:.0f}s)", flush=True)

        # test sugli ultimi 7 giorni
        trval = (sp["train"][0], sp["val"][1])
        twin = fit_twin(RE.rows_in(labs, trval), twin_kind)
        feat = RE.features_of(labs, twin).reset_index(drop=True)
        trm = in_period(feat, trval)
        tem = feat["DATE_TIME"] >= sp["test"][0]
        out["test"][g] = {}
        for fam, ch in chosen[g].items():
            m = ch["make"]().fit(feat, trm, features)
            sc = m.score(feat)
            sc = calibrate(sc, ch["cal"]) if ch["cal"] else sc
            out["test"][g][fam] = {"model": ch["name"], **evaluate_score(feat, tem, sc, ch["thr"])}
            o = out["test"][g][fam]
            print(f"[test] {g} {fam}: AP={o['AP']} lift={o['lift']} ev={o['events_at_threshold']['events_anticipated']}"
                  f"/{o['events_at_threshold']['n_events']} ({time.time() - t0:.0f}s)", flush=True)
        (C.RESULTS_DIR / "benchmark.json").write_text(json.dumps(RE.jsonable(out), indent=2, ensure_ascii=False))

    # tra impianti: configurazione scelta sulla sorgente, addestramento su tutti i 34 giorni
    for src, tgt in [(1, 2), (2, 1)]:
        g = f"P{src}"
        sel = M["selection"][g]
        twin = fit_twin(labeled[src], sel["twin_selected"])
        fs = build_features(labeled[src], twin).reset_index(drop=True)
        ft = build_features(labeled[tgt], twin).reset_index(drop=True)
        key = f"P{src}_to_P{tgt}"
        out["cross_plant"][key] = {}
        for fam, ch in chosen[g].items():
            m = ch["make"]().fit(fs, fs["DATE_TIME"].notna(), sel["features"])
            sc = m.score(ft)
            sc = calibrate(sc, ch["cal"]) if ch["cal"] else sc
            out["cross_plant"][key][fam] = {"model": ch["name"],
                                            **evaluate_score(ft, ft["DATE_TIME"].notna(), sc, ch["thr"])}
            o = out["cross_plant"][key][fam]
            print(f"[cross] {key} {fam}: AP={o['AP']} lift={o['lift']} ({time.time() - t0:.0f}s)", flush=True)
        (C.RESULTS_DIR / "benchmark.json").write_text(json.dumps(RE.jsonable(out), indent=2, ensure_ascii=False))
    out["paired_vs_extra_trees_P1+2_test"] = paired_vs_reference(labeled, M, sp, out)
    (C.RESULTS_DIR / "benchmark.json").write_text(json.dumps(RE.jsonable(out), indent=2, ensure_ascii=False))
    for lang in ("it", "en"):
        make_figure(out, lang)
    print(f"Fatto in {time.time() - t0:.0f}s")


def paired_vs_reference(labeled, M, sp, out, ref="Extra Trees"):
    """Differenza di AP rispetto al modello principale sul test P1+P2, con bootstrap appaiato per giorni."""
    labs = [labeled[1], labeled[2]]
    sel = M["selection"]["P1+2"]
    trval = (sp["train"][0], sp["val"][1])
    twin = fit_twin(RE.rows_in(labs, trval), sel["twin_selected"])
    feat = RE.features_of(labs, twin).reset_index(drop=True)
    trm, tem = in_period(feat, trval), feat["DATE_TIME"] >= sp["test"][0]
    sc = {}
    for fam in FAMILIES:
        name = out["validation"]["P1+2"][fam]["selected"]
        m = FAMILIES[fam][name]().fit(feat, trm, sel["features"])
        s, on, yb, sc[fam] = onset(feat, tem, m.score(feat))
    days = s["DATE_TIME"].dt.date.values[on]
    by_day = {d: np.where(days == d)[0] for d in np.unique(days)}
    ud = np.array(list(by_day))
    rng = np.random.default_rng(C.RANDOM_STATE)
    res = {}
    for fam in FAMILIES:
        if fam == ref:
            continue
        diffs = []
        for _ in range(C.N_BOOTSTRAP):
            i = np.concatenate([by_day[d] for d in rng.choice(ud, len(ud))])
            if yb[i].any():
                diffs.append(RE.safe_ap(yb[i], sc[fam][i]) - RE.safe_ap(yb[i], sc[ref][i]))
        diffs = np.array(diffs)
        res[fam] = {"delta_AP": round(RE.safe_ap(yb, sc[fam]) - RE.safe_ap(yb, sc[ref]), 4),
                    "CI95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
                    "share_better": round(float((diffs > 0).mean()), 3)}
    return res


# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------
FAMILY_EN = {"Regressione logistica": "Logistic regression"}


def make_figure(B: dict, lang: str = "it") -> None:
    from decimal import ROUND_HALF_UP, Decimal

    import matplotlib.pyplot as plt

    from pv_fault import plots as P
    en = lang == "en"
    sep = "." if en else ","
    r3 = lambda v: str(Decimal(str(v)).quantize(Decimal("0.001"), ROUND_HALF_UP)).replace(".", sep)
    order = sorted(B["test"]["P1+2"], key=lambda f: B["validation"]["P1+2"][f]["AP_mean"])
    uns = {"Isolation Forest", "LSTM Autoencoder"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))
    fig.subplots_adjust(wspace=0.55, left=0.15, right=0.98, bottom=0.14, top=0.88)
    panels = [(axes[0], ("test", "P1+2"), "a) Test P1+P2 (11–17/06), " +
               ("configuration chosen on validation" if en else "configurazione scelta in validazione")),
              (axes[1], ("cross_plant", "P1_to_P2"), "b) " + ("Blind transfer" if en else "Trasferimento cieco") +
               " P1 → P2 (34 " + ("days" if en else "giorni") + ")")]
    for ax, key, title in panels:
        d = B[key[0]][key[1]]
        y = np.arange(len(order))
        ap = [d[f]["AP"] for f in order]
        lo = [d[f]["AP"] - d[f]["CI95_AP"]["low"] for f in order]
        hi = [d[f]["CI95_AP"]["high"] - d[f]["AP"] for f in order]
        col = [P.SERIES[1] if f == "Extra Trees" else (P.MUTED if f in uns else P.SERIES[0]) for f in order]
        ax.barh(y, ap, color=col, height=0.62, xerr=[lo, hi], error_kw=dict(ecolor="#555", lw=0.8, capsize=2.5))
        for yi, v, h in zip(y, ap, hi):
            if v >= 0.095:
                ax.text(0.006, yi, r3(v), va="center", fontsize=8, color="white", fontweight="bold")
            else:
                ax.text(v + h + 0.008, yi, r3(v), va="center", fontsize=8, color="black")
        heur, prev = d[order[0]]["heuristic_AP"], d[order[0]]["prevalence"]
        ax.axvline(heur, color="#c0392b", ls="--", lw=1)
        ax.axvline(prev, color=P.MUTED, ls=":", lw=1)
        ax.text(heur, len(order) - 0.35, (" simple rule " if en else " euristica ") + r3(heur), color="#c0392b", fontsize=8)
        ax.text(prev, -0.95, (" prevalence " if en else " prevalenza ") + r3(prev), color="#666", fontsize=8)
        if key[0] == "test":
            va = [B["validation"]["P1+2"][f]["AP_mean"] for f in order]
            ax.scatter(va, y, marker="D", s=22, color="black", zorder=3,
                       label="mean validation AP" if en else "AP media in validazione")
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        names = [(FAMILY_EN.get(f, f) if en else f) + ((" (unsupervised)" if en else " (non superv.)") if f in uns else "")
                 for f in order]
        ax.set_yticks(y, names, fontsize=8.5)
        ax.set_ylim(-1.3, len(order) - 0.1)
        ax.set_xlim(0, 0.62)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", sep)))
        ax.set_xlabel("Test average precision (bar = 95% CI, day-block bootstrap)" if en else
                      "Average Precision sul test (barra = IC 95% bootstrap a blocchi giornalieri)", fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
    out = C.RESULTS_DIR / "figures" / ("en" if en else "") / "fig11_benchmark_modelli.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
