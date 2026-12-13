"""Addestramento, validazione e test del modello.

    python scripts/run_experiments.py            # circa 10 minuti
    python scripts/run_experiments.py --fast     # senza analisi di sensibilità

Passi:
  1. pulizia ed etichette per ciascun impianto;
  2. scelta di gemello digitale, gruppi di feature, classificatore e soglia con una
     validazione in avanti su due finestre di 7 giorni (giorni 14-20 e 21-27);
  3. test sugli ultimi 7 giorni (P1, P2, P1+P2) e tra impianti (P1->P2, P2->P1);
  4. intervalli di confidenza, metriche per evento, sensibilità;
  5. modello finale con la configurazione scelta su P1+P2, riaddestrato su tutti i dati.

Il metodo è descritto in docs/relazione.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pv_fault import config as C  # noqa: E402
from pv_fault import plots  # noqa: E402
from pv_fault.data_cleaning import load_clean_plant  # noqa: E402
from pv_fault.evaluation import (best_f1_threshold, binary_at_threshold,  # noqa: E402
                                 classification_metrics, day_block_bootstrap, event_metrics,
                                 onset_metrics, regression_metrics, skill_score)
from pv_fault.features import FORECAST_FEATURES, SEASONAL_GROUPS, TWIN_FEATURES  # noqa: E402
from pv_fault.labeling import plant_level_diagnostics  # noqa: E402
from pv_fault.models import (TWIN_CANDIDATES, classifier_candidates, electrical_risk,  # noqa: E402
                             fit_calibration, calibrate, fit_classifier, fit_twin,
                             persistence_baseline, predict_hybrid, twin_training_rows)
from pv_fault.pipeline import build_features, day_split, in_period, label_and_normalize  # noqa: E402

EL = (1, 2)  # classi "guasto elettrico"
VERSION = "2.0"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def samples_of(feat: pd.DataFrame, mask=None) -> pd.DataFrame:
    ok = (feat["LABEL"] >= 0) & feat["TARGET"].notna()
    if mask is not None:
        ok &= mask
    return feat[ok]


def onset_view(s: pd.DataFrame, proba: np.ndarray):
    """Sottoinsieme 'insorgenza' (istanti normali da almeno 1 h) + etichetta e punteggio elettrici."""
    on = s["IS_ONSET_CANDIDATE"].values
    y = s["TARGET"].astype(int).values[on]
    return on, np.isin(y, EL), electrical_risk(proba[on])


def safe_ap(y_bin, score):
    return float(average_precision_score(y_bin, score)) if 0 < y_bin.sum() < len(y_bin) else np.nan


def features_of(labs: list, twin) -> pd.DataFrame:
    """Feature calcolate impianto per impianto (le grandezze d'impianto non vanno mescolate)."""
    return pd.concat([build_features(lab, twin) for lab in labs], ignore_index=True)


def rows_in(labs: list, period: tuple, cut_horizon: bool = True) -> pd.DataFrame:
    if cut_horizon:
        return pd.concat([lab[in_period(lab, period)] for lab in labs])
    a, b = period
    return pd.concat([lab[(lab["DATE_TIME"] >= a) & (lab["DATE_TIME"] < b)] for lab in labs])


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


# ---------------------------------------------------------------------------
# Selezione: validazione in avanti su più finestre
# ---------------------------------------------------------------------------
def select_model(labs: list, days: list, log: dict) -> dict:
    """Sceglie gemello, gruppi di feature, classificatore e soglia senza toccare il test."""
    folds = [((days[0], days[a]), (days[a], days[b])) for a, b in C.CV_FOLDS]

    # 1) gemello digitale: nRMSE medio sulle finestre di validazione
    twin_scores = {k: [] for k in TWIN_CANDIDATES}
    for tr_p, va_p in folds:
        tr = rows_in(labs, tr_p)
        va = twin_training_rows(rows_in(labs, va_p, cut_horizon=False))
        for kind in TWIN_CANDIDATES:
            m = regression_metrics(va["P_NORM"], fit_twin(tr, kind).predict(va[TWIN_FEATURES]))
            twin_scores[kind].append(m["nRMSE_%"])
    twin_kind = min(twin_scores, key=lambda k: np.mean(twin_scores[k]))

    # feature per ogni finestra (gemello addestrato solo sul train della finestra)
    fold_data = []
    for tr_p, va_p in folds:
        twin = fit_twin(rows_in(labs, tr_p), twin_kind)
        feat = features_of(labs, twin)
        fold_data.append((samples_of(feat, in_period(feat, tr_p)), samples_of(feat, in_period(feat, va_p))))

    def cross_val(name: str, feats: list):
        aps, ys, scores = [], [], []
        for tr, va in fold_data:
            model = fit_classifier(tr, name, feats)
            on, yb, score = onset_view(va, model.predict_proba(va))
            aps.append(safe_ap(yb, score))
            ys.append(yb)
            scores.append(score)
        return aps, np.concatenate(ys), np.concatenate(scores)

    # 2) gruppi di feature di ricorrenza, confrontati con il modello di riferimento
    base_aps = cross_val(C.REFERENCE_MODEL, FORECAST_FEATURES)[0]
    ablation = {"base": {"AP_folds": [r4(a) for a in base_aps], "AP_mean": r4(np.nanmean(base_aps)),
                         "accepted": True}}

    def judge(aps):
        delta = np.array(aps) - np.array(base_aps)
        delta = delta[np.isfinite(delta)]
        return bool(len(delta) and delta.mean() > 0 and delta.min() >= -C.FEATURE_TOLERANCE)

    accepted = []
    for grp, cols in SEASONAL_GROUPS.items():
        aps = cross_val(C.REFERENCE_MODEL, FORECAST_FEATURES + cols)[0]
        ok = judge(aps)
        ablation[grp] = {"AP_folds": [r4(a) for a in aps], "AP_mean": r4(np.nanmean(aps)), "accepted": ok}
        if ok:
            accepted.append(grp)
    options = {g: FORECAST_FEATURES + SEASONAL_GROUPS[g] for g in accepted}
    if len(accepted) > 1:
        union = list(dict.fromkeys(c for g in accepted for c in SEASONAL_GROUPS[g]))
        aps = cross_val(C.REFERENCE_MODEL, FORECAST_FEATURES + union)[0]
        ablation["unione_accettati"] = {"AP_folds": [r4(a) for a in aps], "AP_mean": r4(np.nanmean(aps)),
                                        "accepted": judge(aps)}
        if judge(aps):
            options["unione_accettati"] = FORECAST_FEATURES + union
    if options:
        feat_set = max(options, key=lambda g: ablation[g]["AP_mean"])
        features = options[feat_set]
    else:
        feat_set, features = "base", list(FORECAST_FEATURES)

    # 3) classificatore: AP media sulle finestre
    clf_scores, oof = {}, {}
    for name in classifier_candidates():
        aps, yb, score = cross_val(name, features)
        clf_scores[name] = {"AP_folds": [r4(a) for a in aps], "AP_mean": r4(np.nanmean(aps))}
        oof[name] = (yb, score)
    # riferimento senza apprendimento: rischio = 1 - r_peer medio dell'ultima ora
    heur = []
    for _, va in fold_data:
        on = va["IS_ONSET_CANDIDATE"].values
        yb = va["TARGET"].isin(EL).values[on]
        heur.append(safe_ap(yb, (1 - va["R_PEER_MEAN_1H"].fillna(1)).values[on]))
    clf_scores["euristica_1-r_peer_1h"] = {"AP_folds": [r4(a) for a in heur], "AP_mean": r4(np.nanmean(heur))}
    best = max(classifier_candidates(), key=lambda k: np.nan_to_num(clf_scores[k]["AP_mean"], nan=-1))

    # 4) calibrazione e soglia sulle predizioni fuori campione delle due finestre
    yb, score = oof[best]
    cal = fit_calibration(yb, score) if yb.any() else None
    if cal is not None:
        score = calibrate(score, cal)
    thr, f1v = best_f1_threshold(yb, score) if yb.any() else (0.5, 0.0)
    n_pos = [int(va[va["IS_ONSET_CANDIDATE"]]["TARGET"].isin(EL).sum()) for _, va in fold_data]
    log.update({"twin_validation_nRMSE": {k: [round(v, 2) for v in vals] for k, vals in twin_scores.items()},
                "twin_selected": twin_kind,
                "feature_ablation": ablation, "feature_set_selected": feat_set, "features": features,
                "classifier_validation": clf_scores, "classifier_selected": best,
                "validation_onset_events": n_pos,
                "validation_onset_prevalence": round(float(yb.mean()), 4),
                "calibration_platt": [round(c, 4) for c in cal] if cal else None,
                "threshold_from_validation": round(thr, 4), "validation_F1_at_threshold": round(f1v, 4)})
    return {"twin": twin_kind, "clf": best, "thr": thr, "features": features, "cal": cal}


# ---------------------------------------------------------------------------
# Valutazione completa su un insieme di test
# ---------------------------------------------------------------------------
def evaluate(model, feat: pd.DataFrame, test_mask, tag: str, store: dict) -> dict:
    thr = model.threshold
    s = samples_of(feat, test_mask)
    y = s["TARGET"].astype(int).values
    yhat, proba = predict_hybrid(model, s)
    pers = persistence_baseline(s)
    res = {"hybrid": classification_metrics(y, yhat, proba),
           "persistence": classification_metrics(y, pers)}
    res["skill_macroF1_vs_persistence"] = skill_score(res["hybrid"]["macro_F1"], res["persistence"]["macro_F1"])

    on, yb, score = onset_view(s, proba)
    yon = y[on]
    res["onset_electrical"] = onset_metrics(yon, yhat[on], proba[on], classes=EL)
    res["onset_any"] = onset_metrics(yon, yhat[on], proba[on], classes=(1, 2, 3))
    res["at_validation_threshold"] = binary_at_threshold(yb, score, thr)
    q = np.quantile(score, 1 - C.ALARM_BUDGET) if len(score) else 1.0
    res["at_alarm_budget"] = {**binary_at_threshold(yb, score, q), "budget": C.ALARM_BUDGET}
    heur = (1 - s["R_PEER_MEAN_1H"].fillna(1)).values[on]
    res["heuristic_AP"] = r4(safe_ap(yb, heur))

    # intervalli di confidenza (bootstrap per giorni)
    days_on = s["DATE_TIME"].dt.date.values[on]
    res["CI95_AP_electrical"] = day_block_bootstrap(days_on, lambda i: safe_ap(yb[i], score[i]))
    days = s["DATE_TIME"].dt.date.values
    res["CI95_macroF1_hybrid_minus_persistence"] = day_block_bootstrap(
        days, lambda i: f1_score(y[i], yhat[i], average="macro", labels=sorted(set(y[i]) | set(yhat[i])))
        - f1_score(y[i], pers[i], average="macro", labels=sorted(set(y[i]) | set(pers[i]))))

    # eventi: allarme = istante normale con P(guasto elettrico) >= soglia
    full = feat[test_mask].copy()
    for key, cut in [("events_at_validation_threshold", thr), ("events_at_alarm_budget", q)]:
        full["ALARM"] = False
        full.loc[s.index[on][score >= cut], "ALARM"] = True
        res[key] = event_metrics(full)

    if yb.any():
        p, r, _ = precision_recall_curve(yb, score)
        store[f"pr_{tag}"] = (r, p, float(yb.mean()))
        bins = np.unique(np.quantile(score, np.linspace(0, 1, 11)))
        idx = np.clip(np.digitize(score, bins[1:-1]), 0, len(bins) - 2)
        store[f"cal_{tag}"] = (pd.Series(score).groupby(idx).mean().values,
                               pd.Series(yb).groupby(idx).mean().values)
    store[f"cm_{tag}"] = res["hybrid"]["confusion_matrix"]
    return res


def export_predictions(model, feat, path):
    s = samples_of(feat)
    _, proba = predict_hybrid(model, s)
    out = s[["DATE_TIME", "PLANT", "SOURCE_KEY", "LABEL", "STATE", "TARGET", "R_PEER", "P_NORM",
             "TWIN_PRED", "IRRADIATION", "MODULE_TEMPERATURE", "IS_ONSET_CANDIDATE"]].copy()
    for c, n in C.CLASS_NAMES.items():
        out[f"P_{n}"] = proba[:, c].round(4)
    out["P_ELETTRICO"] = electrical_risk(proba).round(4)
    out["ALARM"] = (out["STATE"] == 0) & (out["P_ELETTRICO"] >= model.threshold)
    for c in ["R_PEER", "P_NORM", "TWIN_PRED", "IRRADIATION", "MODULE_TEMPERATURE"]:
        out[c] = out[c].round(4)
    out.to_csv(path, index=False, compression="gzip")


def permutation_ap(model, s: pd.DataFrame) -> dict:
    """Calo di AP permutando una feature alla volta (sul target, solo istanti di insorgenza)."""
    s = s[s["IS_ONSET_CANDIDATE"]]
    yb = s["TARGET"].isin(EL).values
    if not yb.any():
        return {}

    def scorer(est, X, yy):
        return safe_ap(yy, electrical_risk(est.predict_proba(X.assign(STATE=0))))

    pi = permutation_importance(model, s[model.features], yb, scoring=scorer, n_repeats=3,
                                random_state=C.RANDOM_STATE, n_jobs=1)
    imp = {f: round(float(v), 4) for f, v in zip(model.features, pi.importances_mean)}
    return dict(sorted(imp.items(), key=lambda kv: -kv[1])[:12])


# ---------------------------------------------------------------------------
def main(fast: bool = False):
    t0 = time.time()
    for d in (C.RESULTS_DIR, C.FIG_DIR, C.MODEL_DIR, C.RESULTS_DIR / "predictions"):
        d.mkdir(parents=True, exist_ok=True)

    # 1) pulizia ed etichette
    labeled, reports, splits = {}, {}, {}
    for p in C.PLANTS:
        clean_df, rep = load_clean_plant(p)
        lab = label_and_normalize(clean_df)
        rep["k_plant_kW_per_kWm2"] = round(lab.attrs["k_plant"], 1)
        rep["plant_diagnostics"] = plant_level_diagnostics(lab)
        day = lab[lab["LABEL"] >= 0]
        rep["label_distribution_daylight_slots"] = {C.CLASS_NAMES[c]: int((day["LABEL"] == c).sum())
                                                    for c in C.CLASS_NAMES}
        labeled[p], reports[p], splits[p] = lab, rep, day_split(lab)
        (C.RESULTS_DIR / f"cleaning_report_plant{p}.json").write_text(
            json.dumps(jsonable(rep), indent=2, ensure_ascii=False))
    days = sorted(labeled[1]["DATE_TIME"].dt.normalize().unique())
    print(f"[1] pulizia ed etichette ok ({time.time() - t0:.0f}s)")

    def fmt(d):
        return str(pd.Timestamp(d).date())

    M: dict = {"version": VERSION,
               "protocol": {"split_days": C.SPLIT_DAYS, "horizon_min": C.HORIZON_SLOTS * 15,
                            "alarm_budget": C.ALARM_BUDGET, "n_bootstrap": C.N_BOOTSTRAP,
                            "label_thresholds": {"trip": C.TRIP_RATIO, "under": C.UNDER_RATIO},
                            "cv_folds": [{"train": [fmt(days[0]), fmt(days[a - 1])],
                                          "val": [fmt(days[a]), fmt(days[b - 1])]} for a, b in C.CV_FOLDS],
                            "feature_tolerance": C.FEATURE_TOLERANCE, "reference_model": C.REFERENCE_MODEL,
                            "splits": {p: {k: [str(a.date()), str((b - pd.Timedelta(days=1)).date())]
                                           for k, (a, b) in splits[p].items()} for p in C.PLANTS}},
               "selection": {}, "twin_test": {}, "in_plant_test": {}, "cross_plant": {}}
    store: dict = {}

    # 2) selezione (i due impianti coprono gli stessi giorni)
    groups = {1: [labeled[1]], 2: [labeled[2]], "1+2": [labeled[1], labeled[2]]}
    chosen = {}
    for g, labs in groups.items():
        log: dict = {}
        chosen[g] = select_model(labs, days, log)
        M["selection"][f"P{g}"] = log
        print(f"[2] P{g}: twin={chosen[g]['twin']} feature={log['feature_set_selected']} "
              f"clf={chosen[g]['clf']} soglia={chosen[g]['thr']:.3f} ({time.time() - t0:.0f}s)")

    # 3) test in-impianto (e combinato): train+val -> ultimi 7 giorni
    sp = splits[1]
    trval_period = (sp["train"][0], sp["val"][1])
    for g, labs in groups.items():
        ch = chosen[g]
        trval = rows_in(labs, trval_period)
        tn = twin_training_rows(pd.concat([lab[lab["DATE_TIME"] >= sp["test"][0]] for lab in labs]))
        M["twin_test"][f"P{g}_test"] = {
            k: regression_metrics(tn["P_NORM"], fit_twin(trval, k).predict(tn[TWIN_FEATURES]))
            for k in TWIN_CANDIDATES}
        twin = fit_twin(trval, ch["twin"])
        feat = features_of(labs, twin)
        model = fit_classifier(samples_of(feat, in_period(feat, trval_period)),
                               ch["clf"], ch["features"], ch["thr"], ch["cal"])
        test_mask = feat["DATE_TIME"] >= sp["test"][0]
        M["in_plant_test"][f"P{g}"] = evaluate(model, feat, test_mask, f"P{g}_in", store)
        if g == "1+2":
            pooled = (model, feat[test_mask])
            export_predictions(model, pooled[1], C.RESULTS_DIR / "predictions" / "pooled_test.csv.gz")
        o = M["in_plant_test"][f"P{g}"]
        print(f"[3] P{g} test: AP={o['onset_electrical'].get('AP')} CI={o['CI95_AP_electrical']} "
              f"prev={o['onset_electrical']['prevalence']} ({time.time() - t0:.0f}s)")

    # 4) test tra impianti: tutto un impianto -> tutto l'altro
    for src, tgt in [(1, 2), (2, 1)]:
        ch = chosen[src]
        tn = twin_training_rows(labeled[tgt])
        key = f"P{src}_to_P{tgt}"
        M["twin_test"][key] = {
            k: regression_metrics(tn["P_NORM"], fit_twin(labeled[src], k).predict(tn[TWIN_FEATURES]))
            for k in TWIN_CANDIDATES}
        twin = fit_twin(labeled[src], ch["twin"])
        f_src, f_tgt = build_features(labeled[src], twin), build_features(labeled[tgt], twin)
        model = fit_classifier(samples_of(f_src), ch["clf"], ch["features"], ch["thr"], ch["cal"])
        M["cross_plant"][key] = evaluate(model, f_tgt, f_tgt["DATE_TIME"].notna(), key, store)
        export_predictions(model, f_tgt, C.RESULTS_DIR / "predictions" / f"plant{tgt}_cross.csv.gz")
        M["cross_plant"][key]["permutation_importance_AP"] = permutation_ap(model, samples_of(f_tgt))
        o = M["cross_plant"][key]
        print(f"[4] {key}: AP={o['onset_electrical'].get('AP')} CI={o['CI95_AP_electrical']} "
              f"prev={o['onset_electrical']['prevalence']} ({time.time() - t0:.0f}s)")

    # 5) analisi di sensibilità (tra impianti, configurazione fissata)
    if not fast:
        sens = []
        base_under = C.UNDER_RATIO
        for under in (0.75, 0.80, 0.85):
            C.UNDER_RATIO = under
            relab = {p: label_and_normalize(load_clean_plant(p)[0]) for p in C.PLANTS}
            for h in (4, 8, 16):
                for src, tgt in [(1, 2), (2, 1)]:
                    ch = chosen[src]
                    twin = fit_twin(relab[src], ch["twin"])
                    fs = build_features(relab[src], twin, horizon=h)
                    ft = build_features(relab[tgt], twin, horizon=h)
                    model = fit_classifier(samples_of(fs), ch["clf"], ch["features"])
                    st = samples_of(ft)
                    on, yb, score = onset_view(st, model.predict_proba(st))
                    ap = safe_ap(yb, score)
                    sens.append({"under_ratio": under, "horizon_min": h * 15, "scenario": f"P{src}_to_P{tgt}",
                                 "AP": r4(ap), "prevalence": round(float(yb.mean()), 4),
                                 "lift": round(ap / yb.mean(), 2) if yb.any() and np.isfinite(ap) else None})
            print(f"[5] sensibilità under={under} ok ({time.time() - t0:.0f}s)")
        C.UNDER_RATIO = base_under
        M["sensitivity"] = sens

    (C.RESULTS_DIR / "metrics.json").write_text(json.dumps(jsonable(M), indent=2, ensure_ascii=False))

    # 6) modello finale: configurazione scelta su P1+P2, riaddestrata su tutti i 34 giorni
    ch = chosen["1+2"]
    both = pd.concat([labeled[1], labeled[2]], ignore_index=True)
    twin = fit_twin(both, ch["twin"])
    model = fit_classifier(samples_of(features_of([labeled[1], labeled[2]], twin)),
                           ch["clf"], ch["features"], ch["thr"], ch["cal"])
    card = {"version": VERSION, "trained_on": "Plant 1 + Plant 2, 15/05-17/06/2020",
            "twin": ch["twin"], "classifier": ch["clf"], "threshold": round(ch["thr"], 4),
            "calibration_platt": ch["cal"],
            "horizon_min": C.HORIZON_SLOTS * 15, "feature_set": M["selection"]["P1+2"]["feature_set_selected"],
            "features": ch["features"], "twin_features": TWIN_FEATURES, "classes": C.CLASS_NAMES,
            "selection": "AP media su due finestre di validazione (giorni 14-20 e 21-27), P1+P2",
            "expected_performance": "vedi in_plant_test['P1+2'] in results/metrics.json"}
    joblib.dump({"twin": twin, "forecaster": model,
                 "k_plant_default": float(np.mean([labeled[p].attrs["k_plant"] for p in C.PLANTS])),
                 "horizon_slots": C.HORIZON_SLOTS, "version": VERSION, "card": card},
                C.MODEL_DIR / "pv_fault_models.joblib", compress=3)
    (C.MODEL_DIR / "model_card.json").write_text(json.dumps(jsonable(card), indent=2, ensure_ascii=False))
    print(f"[6] modello finale: {ch['twin']} + {ch['clf']} ({time.time() - t0:.0f}s)")

    # 7) figure (in italiano in results/figures, in inglese in results/figures/en) e report
    for lang, fig_dir in (("it", C.FIG_DIR), ("en", C.FIG_DIR / "en")):
        fig_dir.mkdir(parents=True, exist_ok=True)
        plots.set_language(lang)
        plots.completeness_heatmap(labeled, fig_dir / "fig1_completezza_dati.png")
        plots.lag_correlation(reports, fig_dir / "fig2_sincronizzazione_meteo_generazione.png")
        plots.peer_ratio_hist(labeled, fig_dir / "fig3_distribuzione_r_peer.png")
        plots.pr_curves(store, fig_dir / "fig4_curve_precision_recall.png")
        plots.calibration(store, fig_dir / "fig5_calibrazione.png")
        plots.confusion_matrices(store, fig_dir / "fig6_matrici_confusione_cross.png")
        plots.model_selection(M["selection"], fig_dir / "fig7_selezione_modelli.png")
        if "sensitivity" in M:
            plots.sensitivity(M["sensitivity"], fig_dir / "fig8_sensibilita.png")
        plots.example_timeline(pooled[1], pooled[0], fig_dir / "fig9_esempio_timeline.png",
                               plots._("etichette (quadrati) e rischio previsto a 2 h, periodo di test",
                                       "labels (squares) and predicted 2-h risk, test period"))
        plots.feature_ablation(M["selection"], fig_dir / "fig10_gruppi_feature.png")
    plots.set_language("it")
    write_summary(M, card)
    print(f"Fatto in {time.time() - t0:.0f}s. Vedi results/summary.md")


def write_summary(M: dict, card: dict):
    L = [f"# Risultati del modello v{M['version']}\n\nTabelle prodotte da `scripts/run_experiments.py`.\n"]
    folds = ", ".join(f"train {f['train'][0]}→{f['train'][1]} / val {f['val'][0]}→{f['val'][1]}"
                      for f in M["protocol"]["cv_folds"])
    splits = M["protocol"]["splits"]
    test = (splits.get(1) or splits.get("1"))["test"]
    L.append(f"Validazione in avanti su due finestre ({folds}); test {test[0]}→{test[1]}. "
             f"Orizzonte {M['protocol']['horizon_min']} min, bootstrap {M['protocol']['n_bootstrap']} "
             "ricampionamenti per giorni.\n")
    L.append("## 1. Selezione\n")
    for p, s in M["selection"].items():
        L.append(f"**{p}**: gemello `{s['twin_selected']}`, feature `{s['feature_set_selected']}`, "
                 f"classificatore `{s['classifier_selected']}`, soglia {s['threshold_from_validation']} "
                 f"(F1 fuori campione {s['validation_F1_at_threshold']}); insorgenze in validazione "
                 f"{s['validation_onset_events']}, prevalenza {s['validation_onset_prevalence']}.\n")
        L.append("| Gemello | nRMSE % (finestre) |\n|---|---|")
        for k, v in s["twin_validation_nRMSE"].items():
            L.append(f"| {k} | {v} |")
        L.append(f"\n| Gruppo di feature ({M['protocol']['reference_model']}) | AP finestre | AP media | Accettato |"
                 "\n|---|---|---:|---|")
        for k, v in s["feature_ablation"].items():
            L.append(f"| {k} | {v['AP_folds']} | {v['AP_mean']} | {'sì' if v['accepted'] else 'no'} |")
        L.append("\n| Classificatore | AP finestre | AP media |\n|---|---|---:|")
        for k, v in sorted(s["classifier_validation"].items(), key=lambda kv: -np.nan_to_num(kv[1]["AP_mean"] or 0)):
            L.append(f"| {k} | {v['AP_folds']} | {v['AP_mean']} |")
        L.append("")

    L.append("## 2. Gemello digitale sul test\n")
    L.append("| Scenario | Modello | nRMSE % | R² | MAE |\n|---|---|---:|---:|---:|")
    for sc, d in M["twin_test"].items():
        for k, m in d.items():
            L.append(f"| {sc} | {k} | {m['nRMSE_%']} | {m['R2']} | {m['MAE']} |")

    L.append("\n## 3. Insorgenza di guasti elettrici (metrica primaria: AUC-PR)\n")
    L.append("| Scenario | Slot positivi | Prevalenza | AP [IC95] | Lift | AP euristica | "
             "Soglia val: P / R / F1 | Budget 2%: P / R / F1 |\n|---|---:|---:|---|---:|---:|---|---|")
    rows = [(f"{k} test ultimi 7 gg", v) for k, v in M["in_plant_test"].items()] + \
           [(f"{k} tra impianti", v) for k, v in M["cross_plant"].items()]
    for name, r in rows:
        o, ci, a, b = r["onset_electrical"], r["CI95_AP_electrical"], r["at_validation_threshold"], r["at_alarm_budget"]
        L.append(f"| {name} | {o['n_positive']} | {o['prevalence']} | {o.get('AP')} [{ci['low']}–{ci['high']}] | "
                 f"{o.get('lift_AP_over_prevalence')} | {r['heuristic_AP']} | "
                 f"{a['precision']} / {a['recall']} / {a['F1']} | {b['precision']} / {b['recall']} / {b['F1']} |")

    L.append("\n## 4. Eventi (inizio di un guasto elettrico preceduto da stato normale)\n")
    L.append("| Scenario | Regola | Eventi | Anticipati | Recall evento | Anticipo mediano (min) | "
             "Episodi di allarme | Falsi / inverter·giorno |\n|---|---|---:|---:|---:|---:|---:|---:|")
    for name, r in rows:
        for rule, k in [("soglia val", "events_at_validation_threshold"), ("budget 2%", "events_at_alarm_budget")]:
            e = r[k]
            L.append(f"| {name} | {rule} | {e['n_events']} | {e['events_anticipated']} | {e['event_recall']} | "
                     f"{e['median_lead_min']} | {e['alarm_episodes']} | {e['false_alarms_per_inverter_day']} |")

    L.append("\n## 5. Stato a +2 h (4 classi): sistema completo vs persistenza\n")
    L.append("| Scenario | Sistema macro-F1 / MCC | Persistenza macro-F1 / MCC | Δ macro-F1 [IC95] |\n|---|---|---|---|")
    for name, r in rows:
        h, p_, ci = r["hybrid"], r["persistence"], r["CI95_macroF1_hybrid_minus_persistence"]
        L.append(f"| {name} | {h['macro_F1']} / {h['MCC']} | {p_['macro_F1']} / {p_['MCC']} | "
                 f"{round(h['macro_F1'] - p_['macro_F1'], 4)} [{ci['low']}–{ci['high']}] |")

    if "sensitivity" in M:
        L.append("\n## 6. Sensibilità (tra impianti, AP e lift)\n")
        L.append("| Soglia sottoprestazione | Orizzonte | P1→P2 AP (lift) | P2→P1 AP (lift) |\n|---:|---:|---|---|")
        sd = pd.DataFrame(M["sensitivity"])
        for (u, h), g in sd.groupby(["under_ratio", "horizon_min"]):
            a = g.set_index("scenario")
            L.append(f"| {u} | {h} min | {a.loc['P1_to_P2', 'AP']} ({a.loc['P1_to_P2', 'lift']}) | "
                     f"{a.loc['P2_to_P1', 'AP']} ({a.loc['P2_to_P1', 'lift']}) |")

    L.append("\n## 7. Importanza delle feature (permutazione, calo di AP sul target)\n")
    for k, r in M["cross_plant"].items():
        if r.get("permutation_importance_AP"):
            L.append(f"**{k}**: " + ", ".join(f"{f} {v:+.3f}" for f, v in r["permutation_importance_AP"].items()))
    L.append(f"\n## 8. Modello finale\n\n`{card['twin']}` + `{card['classifier']}` con feature "
             f"`{card['feature_set']}`, soglia {card['threshold']}, addestrato su entrambi gli impianti.")
    (C.RESULTS_DIR / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(**vars(ap.parse_args()))
