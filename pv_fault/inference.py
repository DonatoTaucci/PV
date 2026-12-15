"""Applica il modello salvato a nuovi dati SCADA caricati dal sito.

Formati accettati:
- i due file del dataset Kaggle (generazione per inverter + sensore meteo);
- un unico CSV con le colonne di generazione e meteo insieme
  (vedi data/sample/esempio_scada_plant2.csv);
- in generale qualsiasi esportazione con data/ora, inverter e potenza DC: i nomi delle
  colonne vengono riconosciuti in columns.py (e l'utente li può correggere sul sito).

Prima di passare i dati a clean() vengono sistemati i casi che il dataset Kaggle non ha:
campionamento diverso da 15 minuti, potenze in W, irraggiamento o temperature mancanti.
"""
from __future__ import annotations

import gzip
import io

import joblib
import numpy as np
import pandas as pd

from . import columns as cols
from . import config as C
from .data_cleaning import GEN_COLS, WEATHER_COLS, clean, fix_dc_units, parse_datetime
from .labeling import plant_level_diagnostics, plant_scale
from .models import electrical_risk, predict_hybrid
from .pipeline import build_features, label_and_normalize
from .recommendations import recommend

_MODELS = None

MAX_ROWS = 400_000
MAX_CSV_BYTES = 120 * 1024 * 1024  # dopo la decompressione: oltre è sicuramente fuori dal limite di righe
MAX_STEP_MIN = 60       # oltre l'ora il modello (orizzonte 2 h) non ha abbastanza punti
NOCT_SLOPE = 30.0       # °C in più sui moduli per 1 kW/m² (stima tipo NOCT)


class UploadError(ValueError):
    """Errore nei dati caricati, con il messaggio da mostrare all'utente in italiano e in inglese."""

    def __init__(self, it: str, en: str | None = None):
        super().__init__(it)
        self.messages = {"it": it, "en": en or it}

    def text(self, lang: str = "it") -> str:
        return self.messages.get(lang, self.messages["it"])


def load_models(path=C.MODEL_DIR / "pv_fault_models.joblib"):
    global _MODELS
    if _MODELS is None:
        _MODELS = joblib.load(path)
    return _MODELS


def read_csv(raw: bytes) -> pd.DataFrame:
    if raw[:2] == b"\x1f\x8b":  # CSV compresso con gzip (il sito comprime i file grandi prima di inviarli)
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
                raw = f.read(MAX_CSV_BYTES + 1)
        except (OSError, EOFError):
            raise UploadError("Il file compresso è danneggiato.", "The compressed file is corrupted.") from None
        if len(raw) > MAX_CSV_BYTES:
            raise UploadError("Il file decompresso è troppo grande.", "The decompressed file is too large.")
    text = raw.decode("utf-8-sig", errors="replace")
    sep = ";" if text[:2000].count(";") > text[:2000].count(",") else ","
    # con il separatore ";" di solito la virgola è il separatore decimale
    df = pd.read_csv(io.StringIO(text), sep=sep, decimal="," if sep == ";" else ".")
    if len(df) > MAX_ROWS:
        raise UploadError(f"Il file ha {len(df):,} righe: il limite è {MAX_ROWS:,} "
                          "(circa 3 mesi di un impianto da 30 inverter).",
                          f"The file has {len(df):,} rows: the limit is {MAX_ROWS:,} "
                          "(about 3 months of a 30-inverter plant).")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _step_minutes(t: pd.Series, keys: pd.Series | None = None) -> float:
    """Passo di campionamento più frequente, in minuti."""
    d = t.groupby(keys).diff() if keys is not None else t.sort_values().diff()
    d = d[d > pd.Timedelta(0)].dt.total_seconds() / 60
    return float(d.mode().iloc[0]) if len(d) else float("nan")


def _to_15min(df: pd.DataFrame, value_cols: list[str], step: float, key: str | None = None) -> pd.DataFrame:
    """Porta i dati sulla griglia di 15 minuti.

    Passo più fitto: media dei valori nel quarto d'ora. Passo più largo (30, 60 min): ogni misura
    vale per tutto il suo intervallo, cioè viene ripetuta negli istanti da 15 minuti che copre.
    Non interpoliamo: una sola lettura a zero in mezzo alla giornata è un fermo di mezz'ora e
    deve restare tale, non diventare una rampa. Una misura mancante resta mancante.
    """
    if step < 15:
        df = df.assign(DATE_TIME=df["DATE_TIME"].dt.floor(C.FREQ))
        by = ["DATE_TIME", key] if key else ["DATE_TIME"]
        return df.groupby(by, as_index=False)[value_cols].mean()
    hold = int(round(step / 15)) - 1
    out = []
    groups = df.groupby(key) if key else [(None, df)]
    for k, d in groups:
        d = d.assign(DATE_TIME=d["DATE_TIME"].dt.round(C.FREQ)).drop_duplicates("DATE_TIME")
        base = d.set_index("DATE_TIME").sort_index()[value_cols]
        grid = pd.date_range(base.index.min(), base.index.max() + pd.Timedelta(minutes=15 * hold), freq=C.FREQ)
        val = base.reindex(grid, method="ffill", limit=hold)
        val.index.name = "DATE_TIME"
        val = val.reset_index()
        if key:
            val[key] = k
        out.append(val)
    return pd.concat(out, ignore_index=True)


def _estimate_irradiation(gen: pd.DataFrame) -> pd.Series:
    """Irraggiamento stimato dalla produzione quando nel file non c'è.

    Ogni inverter è normalizzato sulla sua potenza massima (99° percentile); per ogni istante si
    prende il 75° percentile tra gli inverter, che non risente di uno o due inverter guasti.
    Il risultato va da 0 (notte) a circa 1 (sole pieno), come un irraggiamento in kW/m².
    """
    g, _ = fix_dc_units(gen)
    cap = g.groupby("SOURCE_KEY")["DC_POWER"].transform(lambda s: s.quantile(0.99))
    frac = (g["DC_POWER"] / cap.replace(0, np.nan)).clip(0, 1.2)
    return frac.groupby(g["DATE_TIME"]).quantile(0.75)


def guess_columns(headers: list[list[str]]) -> list[dict[str, str]]:
    return [cols.guess(h) for h in headers]


def read_upload(files: list[bytes], mappings: list[dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Restituisce (generazione, meteo, info) da uno o due file CSV.

    `mappings` (facoltativo) contiene per ogni file {colonna: ruolo} scelto a mano dall'utente.
    """
    raws = [read_csv(f) for f in files if f]
    if not raws:
        raise UploadError("Nessun file caricato.", "No file uploaded.")
    info: dict = {"columns": [], "conversions": [], "estimated": []}
    frames = []
    for i, raw in enumerate(raws):
        auto = cols.guess(list(raw.columns))
        manual = (mappings or [None] * len(raws))[i] if mappings and i < len(mappings) else None
        mapping = {c: (manual.get(c, "") if manual else auto[c]) for c in raw.columns}
        mapping = {c: r if r in cols.ROLES else "" for c, r in mapping.items()}
        dup = cols.check_mapping(mapping)
        if dup:
            it_ = ", ".join(cols.ROLE_LABELS["it"][r] for r in dup)
            en_ = ", ".join(cols.ROLE_LABELS["en"][r] for r in dup)
            raise UploadError(f"Lo stesso significato è stato assegnato a più colonne: {it_}.",
                              f"The same meaning was assigned to more than one column: {en_}.")
        df, conv = cols.apply(raw, mapping)
        info["columns"].append({"file": i, "mapping": mapping, "manual": bool(manual)})
        info["conversions"] += conv
        frames.append(df)

    gen = next((f for f in frames if {"SOURCE_KEY", "DC_POWER", "DATE_TIME"} <= set(f.columns)), None)
    if gen is None:
        found = ", ".join(f"«{c}»" for raw in raws for c in raw.columns)
        raise UploadError("Non trovo i dati di generazione: servono almeno data e ora, identificativo "
                          f"dell'inverter e potenza DC. Colonne nel file: {found}. Puoi indicare a mano "
                          "il significato di ogni colonna nella tabella che compare dopo aver scelto il file.",
                          "No generation data found: date and time, inverter identifier and DC power are "
                          f"needed. Columns in the file: {found}. You can set the meaning of each column by "
                          "hand in the table that appears after choosing the file.")
    # meteo: un file dedicato se c'è, altrimenti le colonne meteo del file di generazione
    weather_cols = ["IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"]
    wea = next((f for f in frames if f is not gen and "DATE_TIME" in f and set(weather_cols) & set(f.columns)),
               None)
    if wea is None:
        present = [c for c in weather_cols if c in gen]
        wea = gen[["DATE_TIME", *present]].copy()

    for df in (gen, wea):
        try:
            df["DATE_TIME"] = parse_datetime(df["DATE_TIME"].astype(str))
        except (ValueError, TypeError):
            raise UploadError("Non riesco a leggere le date: usa il formato AAAA-MM-GG HH:MM "
                              "oppure GG-MM-AAAA HH:MM.",
                              "Cannot read the dates: use YYYY-MM-DD HH:MM or DD-MM-YYYY HH:MM.") from None
    gen = gen.copy()
    gen["SOURCE_KEY"] = gen["SOURCE_KEY"].astype(str)
    for c in GEN_COLS:
        if c not in gen:
            gen[c] = np.nan
        elif c not in ("DATE_TIME", "SOURCE_KEY"):
            gen[c] = pd.to_numeric(gen[c], errors="coerce")
    wea = wea.copy()
    for c in WEATHER_COLS:
        if c not in wea:
            wea[c] = np.nan
        elif c != "DATE_TIME":
            wea[c] = pd.to_numeric(wea[c], errors="coerce")
    status = None
    if "STATUS" in gen:
        status = gen[["DATE_TIME", "SOURCE_KEY", "STATUS"]].dropna().astype({"STATUS": str})
    gen, wea = gen[GEN_COLS], wea[WEATHER_COLS].groupby("DATE_TIME", as_index=False).mean()
    # unità della DC riga per riga, prima di toccare il campionamento (clean() rifà il controllo)
    gen, info["dc_rows_rescaled"] = fix_dc_units(gen)
    if gen["SOURCE_KEY"].nunique() < 3:
        raise UploadError("Servono almeno 3 inverter: le etichette si basano sul confronto tra inverter.",
                          "At least 3 inverters are needed: the labels come from comparing inverters.")

    # campionamento
    step = _step_minutes(gen["DATE_TIME"], gen["SOURCE_KEY"])
    info["step_minutes"] = step
    if not np.isfinite(step) or step > MAX_STEP_MIN:
        raise UploadError(f"I dati sono registrati ogni {step:.0f} minuti: servono dati almeno orari "
                          "(il modello prevede a 2 ore).",
                          f"The data are recorded every {step:.0f} minutes: at least hourly data are "
                          "needed (the model forecasts 2 hours ahead).")
    if step != 15:
        gen = _to_15min(gen, GEN_COLS[2:], step, key="SOURCE_KEY")[GEN_COLS]
        w_step = _step_minutes(wea["DATE_TIME"])
        if np.isfinite(w_step) and w_step != 15:
            wea = _to_15min(wea, WEATHER_COLS[1:], w_step)[WEATHER_COLS]
        if status is not None:
            if step < 15:
                status = (status.assign(DATE_TIME=status["DATE_TIME"].dt.floor(C.FREQ))
                          .groupby(["DATE_TIME", "SOURCE_KEY"], as_index=False)["STATUS"].last())
            else:
                status = _to_15min(status, ["STATUS"], step, key="SOURCE_KEY").dropna()
    info["status"] = status

    # irraggiamento
    if wea["IRRADIATION"].notna().sum() == 0:
        est = _estimate_irradiation(gen)
        wea = wea.set_index("DATE_TIME").reindex(est.index.union(wea["DATE_TIME"]))
        wea.index.name = "DATE_TIME"
        wea["IRRADIATION"] = est.reindex(wea.index)
        wea = wea.reset_index()
        info["estimated"].append("IRRADIATION")
    elif wea["IRRADIATION"].max() > 20:  # W/m² senza unità nel nome
        wea["IRRADIATION"] = wea["IRRADIATION"] / 1000
        info["conversions"].append({"column": "IRRADIATION", "from": "W/m²", "to": "kW/m²"})
    # temperature: il gemello digitale usa quella dei moduli
    if wea["MODULE_TEMPERATURE"].notna().sum() == 0:
        base = wea["AMBIENT_TEMPERATURE"] if wea["AMBIENT_TEMPERATURE"].notna().any() else 20.0
        wea["MODULE_TEMPERATURE"] = base + NOCT_SLOPE * wea["IRRADIATION"].fillna(0)
        info["estimated"].append("MODULE_TEMPERATURE")
    if wea["AMBIENT_TEMPERATURE"].notna().sum() == 0:
        wea["AMBIENT_TEMPERATURE"] = wea["MODULE_TEMPERATURE"] - NOCT_SLOPE * wea["IRRADIATION"].fillna(0)
        info["estimated"].append("AMBIENT_TEMPERATURE")
    return gen, wea, info


def upload_notes(info: dict, lang: str = "it") -> list[str]:
    """Spiega all'utente cosa è stato ricostruito o convertito."""
    en = lang == "en"
    notes = []
    step = info.get("step_minutes")
    if step and step > 15:
        notes.append(f"The data are recorded every {step:.0f} minutes: the intermediate 15-minute slots are "
                     "filled with the measurement that covers them." if en else
                     f"I dati sono registrati ogni {step:.0f} minuti: gli istanti intermedi da 15 minuti sono "
                     "riempiti con la misura che li copre.")
    elif step and step < 15:
        notes.append(f"The data are recorded every {step:.0f} minutes: they are averaged over 15 minutes." if en
                     else f"I dati sono registrati ogni {step:.0f} minuti: sono mediati sul quarto d'ora.")
    if info.get("dc_rows_rescaled"):
        n = info["dc_rows_rescaled"]
        notes.append(f"{n} rows had the DC power on a different scale from the rest of the plant (for example W "
                     "instead of kW, ratio to AC off by a power of ten): they have been rescaled." if en else
                     f"{n} righe avevano la potenza DC su una scala diversa dal resto dell'impianto (per esempio W "
                     "invece di kW, rapporto con l'AC sbagliato di una potenza di dieci): sono state riscalate.")
    for c in info.get("conversions", []):
        notes.append(f"Column «{c['column']}» converted from {c['from']} to {c['to']}." if en else
                     f"Colonna «{c['column']}» convertita da {c['from']} a {c['to']}.")
    est = info.get("estimated", [])
    if "IRRADIATION" in est:
        notes.append("The file has no irradiation: it is estimated from the output of the inverters. The "
                     "comparison between inverters (the labels) is unaffected, but a stop of the whole plant "
                     "at the same time looks like night and the expected-power curve is only indicative." if en
                     else "Nel file manca l'irraggiamento: è stimato dalla produzione degli inverter. Il confronto "
                     "tra inverter (le etichette) non cambia, ma un fermo di tutto l'impianto nello stesso "
                     "momento sembra notte e la curva della potenza attesa è solo indicativa.")
    temps = [c for c in ("MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE") if c in est]
    if temps:
        names = [cols.ROLE_LABELS[lang if lang in cols.ROLE_LABELS else "it"][c] for c in temps]
        notes.append("Missing " + " and ".join(names) + ": estimated from irradiation (about +30 °C on the "
                     "modules at 1 kW/m²)." if en else
                     "Manca " + " e ".join(names) + ": stimata dall'irraggiamento (circa +30 °C sui moduli "
                     "a 1 kW/m²).")
    return notes


def _r(x, n=3):
    return None if x is None or pd.isna(x) else round(float(x), n)


def analyze_scada(gen: pd.DataFrame, wea: pd.DataFrame, name: str = "upload", lang: str = "it",
                  info: dict | None = None) -> dict:
    models = load_models()
    model, twin = models["forecaster"], models["twin"]
    clean_df, rep = clean(gen, wea, name=name)
    k = plant_scale(clean_df)
    k_note = None
    if not np.isfinite(k):
        k = models["k_plant_default"]
        k_note = ("few full-sun slots: using the average scale of the training data" if lang == "en" else
                  "pochi istanti di sole pieno: uso la scala media dei dati di addestramento")
    df = build_features(label_and_normalize(clean_df, k), twin)
    diag = plant_level_diagnostics(df)

    day = df[df["LABEL"] >= 0].copy()
    if day.empty:
        raise UploadError("Nessun istante diurno nei dati: servono dati con irraggiamento sopra 0,1 kW/m².",
                          "No daytime slots in the data: irradiation above 0.1 kW/m² is needed.")
    yhat, proba = predict_hybrid(model, day)
    day["RISK"] = np.where(day["STATE"] == 0, electrical_risk(proba), np.nan)
    day["PRED"] = yhat
    day["ALARM"] = day["RISK"] >= model.threshold

    t_last = day["DATE_TIME"].max()
    last_day = t_last.normalize()
    now = day[day["DATE_TIME"] == t_last]
    hist = day.groupby("SOURCE_KEY")["LABEL"].value_counts().unstack(fill_value=0)

    inverters = []
    for _, row in now.iterrows():
        inv = row["SOURCE_KEY"]
        pred = C.CLASS_NAMES[int(row["PRED"])]
        p = proba[day.index.get_loc(row.name)]
        today = day[(day["SOURCE_KEY"] == inv) & (day["DATE_TIME"] >= last_day)]
        counts = hist.loc[inv] if inv in hist.index else pd.Series(dtype=int)
        inverters.append({
            "inverter": inv,
            "state_now": C.CLASS_NAMES[int(row["STATE"])],
            "r_peer": _r(row["R_PEER"]),
            "prediction": pred,
            "risk": _r(row["RISK"]),
            "proba": {C.CLASS_NAMES[i]: _r(v) for i, v in enumerate(p)},
            "alarms_today": int(today["ALARM"].sum()),
            "max_risk_today": _r(today["RISK"].max()),
            "fault_slots": {C.CLASS_NAMES[c]: int(counts.get(c, 0)) for c in (1, 2, 3)},
            "recommendation": recommend(pred, lang) if pred != "NORMALE" else None,
        })
    # prima chi è già in guasto, poi per rischio decrescente
    inverters.sort(key=lambda d: (d["state_now"] == "NORMALE", -(d["risk"] or 0)))

    # serie per i grafici: ultimo giorno per inverter, ultimi 3 giorni per l'impianto
    t_axis = sorted(day.loc[day["DATE_TIME"] >= last_day, "DATE_TIME"].unique())
    order = [d["inverter"] for d in inverters]
    piv_risk = day[day["DATE_TIME"] >= last_day].pivot(index="SOURCE_KEY", columns="DATE_TIME", values="RISK")
    piv_lab = day[day["DATE_TIME"] >= last_day].pivot(index="SOURCE_KEY", columns="DATE_TIME", values="LABEL")
    heat = {"times": [pd.Timestamp(t).strftime("%H:%M") for t in t_axis], "inverters": order,
            "risk": [[_r(v) for v in piv_risk.reindex(columns=t_axis).loc[i]] for i in order],
            "label": [[None if pd.isna(v) else int(v) for v in piv_lab.reindex(columns=t_axis).loc[i]]
                      for i in order],
            "threshold": model.threshold}
    recent = df[df["DATE_TIME"] >= last_day - pd.Timedelta(days=2)]
    plant = recent.groupby("DATE_TIME").agg(p=("P_NORM", "median"), twin=("TWIN_PRED", "first"),
                                            irr=("IRRADIATION", "first"),
                                            faulty=("LABEL", lambda s: int((s > 0).sum())))
    plant = plant[plant["irr"].fillna(0) > 0.01]
    plant_series = {"times": [t.strftime("%d/%m %H:%M") for t in plant.index],
                    "measured": [_r(v) for v in plant["p"]], "expected": [_r(v) for v in plant["twin"]],
                    "irradiation": [_r(v) for v in plant["irr"]], "faulty": plant["faulty"].tolist()}

    table = day[["DATE_TIME", "SOURCE_KEY", "LABEL", "R_PEER", "RISK", "ALARM"]].copy()
    table["STATO"] = table["LABEL"].map(C.CLASS_NAMES)
    csv = table.assign(DATE_TIME=table["DATE_TIME"].dt.strftime("%Y-%m-%d %H:%M"),
                       R_PEER=table["R_PEER"].round(3), RISK=table["RISK"].round(3))[
        ["DATE_TIME", "SOURCE_KEY", "STATO", "R_PEER", "RISK", "ALARM"]].to_csv(index=False)

    plant_alerts = []
    if diag.get("irradiance_sensor_suspect_slots", 0) > 4:
        plant_alerts.append({"category": "SENSORE_METEO", "slots": diag["irradiance_sensor_suspect_slots"],
                             **recommend("SENSORE_METEO", lang)})
    if diag.get("thermal_anomaly_slots", 0) > 4:
        plant_alerts.append({"category": "STRESS_TERMICO", "slots": diag["thermal_anomaly_slots"],
                             **recommend("STRESS_TERMICO", lang)})

    n_days = int(rep["days"])
    notes = upload_notes(info or {}, lang)
    if n_days < 7:
        notes.append(f"The data cover {n_days} days: the recurrence features use up to 7 days of "
                     "history, so with less data the risk is estimated with less information." if lang == "en"
                     else f"I dati coprono {n_days} giorni: le feature di ricorrenza usano fino a 7 giorni "
                     "di storia, con meno dati il rischio è stimato con meno informazioni.")
    if k_note:
        notes.append(k_note)

    status_check = None
    st = (info or {}).get("status")
    if st is not None and len(st):
        m = day[["DATE_TIME", "SOURCE_KEY", "LABEL"]].merge(st, on=["DATE_TIME", "SOURCE_KEY"])
        if len(m):
            tab = pd.crosstab(m["STATUS"], m["LABEL"]).reindex(columns=range(len(C.CLASS_NAMES)), fill_value=0)
            tab = tab.loc[tab.sum(1).sort_values(ascending=False).index[:10]]
            status_check = {"classes": [C.CLASS_NAMES[c] for c in tab.columns],
                            "rows": [{"status": str(k), "counts": [int(v) for v in r]} for k, r in tab.iterrows()]}

    counts_now = pd.Series([d["state_now"] for d in inverters]).value_counts()
    return {
        "reference_time": t_last.strftime("%d/%m/%Y %H:%M"),
        "horizon_minutes": models["horizon_slots"] * 15,
        "threshold": model.threshold,
        "k_plant": round(float(k), 1),
        "notes": notes,
        "summary": {"n_inverters": len(inverters), "days": n_days,
                    "faulty_now": int(len(inverters) - counts_now.get("NORMALE", 0)),
                    "at_risk": int(sum(1 for d in inverters if (d["risk"] or 0) >= model.threshold)),
                    "alarms_today": int(sum(d["alarms_today"] for d in inverters))},
        "cleaning": {key: rep.get(key) for key in [
            "raw_rows_generation", "n_inverters", "days", "dc_scale_factor_applied", "dc_rows_rescaled",
            "slots_missing_weather", "weather_slots_imputed_short_gap", "weather_slots_imputed_night",
            "generation_rows_filled_night_zero", "generation_rows_comm_loss_daylight",
            "clock_lag_best_slots", "total_yield_decreases"]},
        "plant_alerts": plant_alerts,
        "inverters": inverters,
        "heatmap": heat,
        "plant_series": plant_series,
        "csv": csv,
        "columns": (info or {}).get("columns", []),
        "status_check": status_check,
        "model_version": models["version"],
    }
