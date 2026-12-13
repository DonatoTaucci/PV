"""Sito del progetto: analisi di nuovi dati SCADA, analisi di descrizioni testuali,
esploratore delle predizioni e risultati di addestramento/validazione/test.

Avvio locale:
    python webapp/app.py            -> http://127.0.0.1:5000

I risultati mostrati vengono da results/ e models/ (prodotti da scripts/run_experiments.py).
Il modello linguistico per le descrizioni è opzionale: si attiva impostando ANTHROPIC_API_KEY e PV_LLM_MODEL.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pv_fault import config as C  # noqa: E402
from pv_fault.assistant import diagnose, llm_available  # noqa: E402
from pv_fault.inference import UploadError, analyze_scada, load_models, read_upload  # noqa: E402
from pv_fault.names import class_label, group_label, model_label  # noqa: E402
from pv_fault.recommendations import recommend  # noqa: E402

import i18n  # noqa: E402
from content import LITERATURE, SYMPTOM_EXAMPLES, V1_RESULTS  # noqa: E402
from i18n import t  # noqa: E402

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
i18n.init_app(app)

METRICS = json.loads((C.RESULTS_DIR / "metrics.json").read_text())
CARD = json.loads((C.MODEL_DIR / "model_card.json").read_text())
REPORTS = {p: json.loads((C.RESULTS_DIR / f"cleaning_report_plant{p}.json").read_text()) for p in C.PLANTS}
SAMPLE = C.ROOT / "data" / "sample" / "esempio_scada_plant2.csv"
# cambia quando cambiano CSS o JS, così il browser non usa una copia vecchia
STATIC = Path(__file__).resolve().parent / "static"
ASSET_VERSION = hashlib.md5(b"".join((STATIC / f).read_bytes() for f in ("style.css", "app.js"))).hexdigest()[:8]

NAV = [("/", {"it": "Panoramica", "en": "Overview"}),
       ("/analizza", {"it": "Analizza dati", "en": "Analyse data"}),
       ("/descrivi", {"it": "Descrivi un problema", "en": "Describe a problem"}),
       ("/esplora", {"it": "Esplora", "en": "Explore"}),
       ("/risultati", {"it": "Risultati", "en": "Results"}),
       ("/metodo", {"it": "Metodo", "en": "Method"})]

# chiave -> (nome, file delle predizioni, gruppo di selezione da cui prendere la soglia)
SCENARIOS = {
    "pooled": ({"it": "Modello P1+P2, ultimi 7 giorni (test)", "en": "P1+P2 model, last 7 days (test)"},
               "pooled_test.csv.gz", "P1+2"),
    "p1_to_p2": ({"it": "Addestrato su P1, applicato a P2", "en": "Trained on P1, applied to P2"},
                 "plant2_cross.csv.gz", "P1"),
    "p2_to_p1": ({"it": "Addestrato su P2, applicato a P1", "en": "Trained on P2, applied to P1"},
                 "plant1_cross.csv.gz", "P2"),
}
_PRED: dict = {}


@app.context_processor
def common():
    lang = i18n.current()
    return {"card": CARD, "nav": NAV, "asset_version": ASSET_VERSION,
            "cls": lambda c: class_label(c, lang), "group": lambda g: group_label(g, lang),
            "model": lambda m: model_label(m, lang),
            # le figure in inglese sono in results/figures/en con lo stesso nome
            "fig": lambda name: f"/figure/en/{name}" if lang == "en" else f"/figure/{name}"}


def scenario_rows():
    """(chiave, nome leggibile, metriche) per ogni scenario di test."""
    names = {"P1": t("Impianto 1", "Plant 1"), "P2": t("Impianto 2", "Plant 2"),
             "P1+2": t("Impianti 1+2", "Plants 1+2")}
    rows = [(k, names[k] + t(", ultimi 7 giorni", ", last 7 days"), v) for k, v in METRICS["in_plant_test"].items()]
    rows += [(k, k.replace("_to_", " → "), v) for k, v in METRICS["cross_plant"].items()]
    return rows


# ---------------------------------------------------------------------------
# Pagine
# ---------------------------------------------------------------------------
@app.get("/")
def overview():
    return render_template("overview.html", m=METRICS["in_plant_test"]["P1+2"], M=METRICS,
                           cross=METRICS["cross_plant"], reports=REPORTS)


@app.route("/analizza", methods=["GET", "POST"])
def analyze():
    if request.method == "GET":
        return render_template("analyze.html", result=None, error=None, sample_name=SAMPLE.name)
    try:
        if request.form.get("esempio"):
            files = [SAMPLE.read_bytes()]
            source = t("dati di esempio", "sample data") + f" ({SAMPLE.name})"
        else:
            uploads = [f for f in request.files.getlist("files") if f and f.filename]
            if not uploads:
                raise UploadError("Seleziona uno o due file CSV.", "Select one or two CSV files.")
            files = [f.read() for f in uploads]
            source = ", ".join(f.filename for f in uploads)
        gen, wea = read_upload(files)
        result = analyze_scada(gen, wea, name="upload", lang=i18n.current())
    except UploadError as e:
        return render_template("analyze.html", result=None, error=e.text(i18n.current()),
                               sample_name=SAMPLE.name), 400
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, KeyError, ValueError) as e:
        app.logger.warning("upload non valido: %s", e)
        return render_template("analyze.html", result=None, sample_name=SAMPLE.name,
                               error=t("Il file non è un CSV leggibile con le colonne attese. "
                                       "Controlla il formato descritto qui sotto.",
                                       "The file is not a readable CSV with the expected columns. "
                                       "Check the format described below.")), 400
    return render_template("analyze.html", result=result, error=None, source=source, sample_name=SAMPLE.name)


@app.get("/analizza/esempio.csv")
def sample_csv():
    return send_from_directory(SAMPLE.parent, SAMPLE.name, as_attachment=True)


@app.route("/descrivi", methods=["GET", "POST"])
def describe():
    text = request.form.get("testo", "").strip() if request.method == "POST" else ""
    lang = i18n.current()
    result = diagnose(text[:4000], use_llm=request.form.get("modo") != "regole", lang=lang) if text else None
    return render_template("describe.html", text=text, result=result, examples=SYMPTOM_EXAMPLES[lang],
                           llm=llm_available())


@app.get("/esplora")
def explore():
    key = request.args.get("scenario", "pooled")
    if key not in SCENARIOS:
        key = "pooled"
    df = predictions(key)
    inverters = sorted(df["SOURCE_KEY"].unique())
    starts = df[df["TARGET"].isin([1, 2]) & df["IS_ONSET_CANDIDATE"] & (df["LABEL"] == 0)]
    # numero di insorgenze (inizio di un guasto) per inverter, per orientarsi
    onset = df[(df["LABEL"].isin([1, 2])) & (df.groupby("SOURCE_KEY")["LABEL"].shift(1) == 0)]
    n_events = onset["SOURCE_KEY"].value_counts().to_dict()
    ranking = starts["SOURCE_KEY"].value_counts()
    default_inv = ranking.index[0] if len(ranking) else inverters[0]
    inv = request.args.get("inverter") or default_inv
    if inv not in inverters:
        inv = default_inv
    days = sorted(df.loc[df["SOURCE_KEY"] == inv, "DAY"].unique())
    inv_onsets = onset[onset["SOURCE_KEY"] == inv]
    default_day = inv_onsets["DAY"].min() if len(inv_onsets) else days[0]
    day = request.args.get("giorno") or default_day
    if day not in days:
        day = default_day
    days_with_events = set(inv_onsets["DAY"])
    sub = df[(df["SOURCE_KEY"] == inv) & (df["DAY"] == day)]
    alarms = []
    for _, r in sub[sub["ALARM"]].iterrows():
        cls = "INVERTER_FERMO" if r["P_INVERTER_FERMO"] >= r["P_SOTTOPRESTAZIONE"] else "SOTTOPRESTAZIONE"
        alarms.append({"time": r["DATE_TIME"].strftime("%H:%M"), "risk": r["P_ELETTRICO"], "cls": cls,
                       "happened": C.CLASS_NAMES.get(int(r["TARGET"]), "?")})
    rec = {c: recommend(c, i18n.current()) for c in {a["cls"] for a in alarms}}
    return render_template("explore.html", scenarios=SCENARIOS, key=key, inverters=inverters, inv=inv,
                           days=days, day=day, alarms=alarms, rec=rec, thr=threshold_of(key),
                           n_events=n_events, days_with_events=days_with_events, series=day_series(sub),
                           under=C.UNDER_RATIO)


@app.get("/api/esplora")
def explore_api():
    key = request.args.get("scenario", "pooled")
    if key not in SCENARIOS:
        abort(404)
    df = predictions(key)
    sub = df[(df["SOURCE_KEY"] == request.args.get("inverter")) & (df["DAY"] == request.args.get("giorno"))]
    if sub.empty:
        abort(404)
    return jsonify(day_series(sub))


@app.get("/risultati")
def results():
    return render_template("results.html", M=METRICS, rows=scenario_rows(), v1=V1_RESULTS)


@app.get("/metodo")
def method():
    return render_template("method.html", M=METRICS, reports=REPORTS, literature=LITERATURE,
                           final=METRICS["in_plant_test"]["P1+2"], cross=METRICS["cross_plant"])


@app.get("/figure/<path:name>")
def figure(name):
    return send_from_directory(C.FIG_DIR, name)


@app.get("/salute")
def health():
    return {"ok": True, "model": CARD["version"]}


@app.errorhandler(404)
def not_found(_):
    return render_template("message.html", title=t("Pagina non trovata", "Page not found"),
                           text=t("L'indirizzo non corrisponde a nessuna pagina del sito.",
                                  "The address does not match any page of the site.")), 404


@app.errorhandler(413)
def too_large(_):
    return render_template("analyze.html", result=None, sample_name=SAMPLE.name,
                           error=t("File troppo grande: il limite è 40 MB in totale.",
                                   "File too large: the limit is 40 MB in total.")), 413


@app.errorhandler(500)
def server_error(_):
    return render_template("message.html", title=t("Errore interno", "Internal error"),
                           text=t("Qualcosa è andato storto durante l'elaborazione. Riprova o controlla il file.",
                                  "Something went wrong while processing. Try again or check the file.")), 500


# ---------------------------------------------------------------------------
# Dati per l'esploratore
# ---------------------------------------------------------------------------
def predictions(key: str) -> pd.DataFrame:
    if key not in _PRED:
        df = pd.read_csv(C.RESULTS_DIR / "predictions" / SCENARIOS[key][1], parse_dates=["DATE_TIME"])
        df = df.sort_values(["SOURCE_KEY", "DATE_TIME"]).reset_index(drop=True)
        df["DAY"] = df["DATE_TIME"].dt.date.astype(str)
        _PRED[key] = df
    return _PRED[key]


def threshold_of(key: str) -> float:
    return METRICS["selection"][SCENARIOS[key][2]]["threshold_from_validation"]


def day_series(sub: pd.DataFrame) -> dict:
    def clean(s):
        return [None if pd.isna(v) else round(float(v), 4) for v in s]
    risk = sub["P_ELETTRICO"].where(sub["STATE"] == 0)
    return {"times": sub["DATE_TIME"].dt.strftime("%H:%M").tolist(),
            "r_peer": clean(sub["R_PEER"].clip(upper=1.6)),
            "p_norm": clean(sub["P_NORM"]), "twin": clean(sub["TWIN_PRED"]),
            "irradiation": clean(sub["IRRADIATION"]),
            "risk": clean(risk), "label": sub["LABEL"].astype(int).tolist(),
            "alarm": sub["ALARM"].astype(bool).tolist()}


# il modello viene caricato all'avvio, così il primo upload non aspetta
load_models()

if __name__ == "__main__":
    app.run(debug=True)
