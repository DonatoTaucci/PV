"""Sito del progetto: analisi di nuovi dati SCADA, analisi di descrizioni testuali,
esploratore delle predizioni e risultati di addestramento/validazione/test.

Avvio locale:
    python webapp/app.py            -> http://127.0.0.1:5000

I risultati mostrati vengono da results/ e models/ (prodotti da scripts/run_experiments.py).
Il modello linguistico per le descrizioni è opzionale: si attiva impostando ANTHROPIC_API_KEY e PV_LLM_MODEL.
"""
from __future__ import annotations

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
from pv_fault.recommendations import recommend  # noqa: E402

from content import LITERATURE, SYMPTOM_EXAMPLES, V1_RESULTS  # noqa: E402

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

METRICS = json.loads((C.RESULTS_DIR / "metrics.json").read_text())
CARD = json.loads((C.MODEL_DIR / "model_card.json").read_text())
REPORTS = {p: json.loads((C.RESULTS_DIR / f"cleaning_report_plant{p}.json").read_text()) for p in C.PLANTS}
SAMPLE = C.ROOT / "data" / "sample" / "esempio_scada_plant2.csv"

NAV = [("/", "Panoramica"), ("/analizza", "Analizza dati"), ("/descrivi", "Descrivi un problema"),
       ("/esplora", "Esplora"), ("/risultati", "Risultati"), ("/metodo", "Metodo")]

SCENARIOS = {
    "pooled": ("Modello P1+P2, ultimi 7 giorni (test)", "pooled_test.csv.gz", "P1+2"),
    "p1_to_p2": ("Addestrato su P1, applicato a P2", "plant2_cross.csv.gz", "P1"),
    "p2_to_p1": ("Addestrato su P2, applicato a P1", "plant1_cross.csv.gz", "P2"),
}
_PRED: dict = {}


@app.context_processor
def common():
    return {"card": CARD, "nav": NAV, "asset_version": CARD["version"]}


def scenario_rows():
    """(chiave, nome leggibile, metriche) per ogni scenario di test."""
    names = {"P1": "Impianto 1", "P2": "Impianto 2", "P1+2": "Impianti 1+2"}
    rows = [(k, f"{names[k]}, ultimi 7 giorni", v) for k, v in METRICS["in_plant_test"].items()]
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
            source = f"dati di esempio ({SAMPLE.name})"
        else:
            uploads = [f for f in request.files.getlist("files") if f and f.filename]
            if not uploads:
                raise UploadError("Seleziona uno o due file CSV.")
            files = [f.read() for f in uploads]
            source = ", ".join(f.filename for f in uploads)
        gen, wea = read_upload(files)
        result = analyze_scada(gen, wea, name="upload")
    except UploadError as e:
        return render_template("analyze.html", result=None, error=str(e), sample_name=SAMPLE.name), 400
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, KeyError, ValueError) as e:
        app.logger.warning("upload non valido: %s", e)
        return render_template("analyze.html", result=None, sample_name=SAMPLE.name,
                               error="Il file non è un CSV leggibile con le colonne attese. "
                                     "Controlla il formato descritto qui sotto."), 400
    return render_template("analyze.html", result=result, error=None, source=source, sample_name=SAMPLE.name)


@app.get("/analizza/esempio.csv")
def sample_csv():
    return send_from_directory(SAMPLE.parent, SAMPLE.name, as_attachment=True)


@app.route("/descrivi", methods=["GET", "POST"])
def describe():
    text = request.form.get("testo", "").strip() if request.method == "POST" else ""
    result = diagnose(text[:4000], use_llm=request.form.get("modo") != "regole") if text else None
    return render_template("describe.html", text=text, result=result, examples=SYMPTOM_EXAMPLES,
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
    rec = {c: recommend(c) for c in {a["cls"] for a in alarms}}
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
    return render_template("message.html", title="Pagina non trovata",
                           text="L'indirizzo non corrisponde a nessuna pagina del sito."), 404


@app.errorhandler(413)
def too_large(_):
    return render_template("analyze.html", result=None, sample_name=SAMPLE.name,
                           error="File troppo grande: il limite è 40 MB in totale."), 413


@app.errorhandler(500)
def server_error(_):
    return render_template("message.html", title="Errore interno",
                           text="Qualcosa è andato storto durante l'elaborazione. Riprova o controlla il file."), 500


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
