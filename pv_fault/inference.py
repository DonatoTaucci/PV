"""Applica il modello salvato a nuovi dati SCADA caricati dal sito.

Formati accettati:
- i due file del dataset Kaggle (generazione per inverter + sensore meteo);
- un unico CSV con le colonne di generazione e meteo insieme
  (vedi data/sample/esempio_scada_plant2.csv).

I nomi di colonna più comuni in italiano/inglese vengono riconosciuti (ALIASES).
"""
from __future__ import annotations

import io
import re

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data_cleaning import GEN_COLS, WEATHER_COLS, clean, parse_datetime
from .labeling import plant_level_diagnostics, plant_scale
from .models import electrical_risk, predict_hybrid
from .pipeline import build_features, label_and_normalize
from .recommendations import recommend

_MODELS = None

ALIASES = {
    "DATE_TIME": ["date_time", "datetime", "timestamp", "time", "data_ora", "data", "ora"],
    "SOURCE_KEY": ["source_key", "inverter", "inverter_id", "id_inverter", "device", "source"],
    "DC_POWER": ["dc_power", "p_dc", "pdc", "potenza_dc", "dc_kw"],
    "AC_POWER": ["ac_power", "p_ac", "pac", "potenza_ac", "ac_kw"],
    "DAILY_YIELD": ["daily_yield", "energia_giornaliera"],
    "TOTAL_YIELD": ["total_yield", "energia_totale"],
    "AMBIENT_TEMPERATURE": ["ambient_temperature", "t_amb", "temperatura_ambiente", "tamb"],
    "MODULE_TEMPERATURE": ["module_temperature", "t_mod", "temperatura_moduli", "tmod"],
    "IRRADIATION": ["irradiation", "irradiance", "irraggiamento", "ghi", "poa", "g"],
}
MAX_ROWS = 400_000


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


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    lookup = {}
    for std, names in ALIASES.items():
        for n in [std.lower(), *names]:
            lookup[n] = std
    ren = {}
    for c in df.columns:
        key = re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
        if key in lookup and lookup[key] not in ren.values():
            ren[c] = lookup[key]
    return df.rename(columns=ren)


def _read_csv(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8-sig", errors="replace")
    sep = ";" if text[:2000].count(";") > text[:2000].count(",") else ","
    # con il separatore ";" di solito la virgola è il separatore decimale
    df = pd.read_csv(io.StringIO(text), sep=sep, decimal="," if sep == ";" else ".")
    if len(df) > MAX_ROWS:
        raise UploadError(f"Il file ha {len(df):,} righe: il limite è {MAX_ROWS:,} "
                          "(circa 3 mesi di un impianto da 30 inverter).",
                          f"The file has {len(df):,} rows: the limit is {MAX_ROWS:,} "
                          "(about 3 months of a 30-inverter plant).")
    return _normalize_columns(df)


def read_upload(files: list[bytes]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restituisce (generazione, meteo) da uno o due file CSV."""
    frames = [_read_csv(f) for f in files if f]
    if not frames:
        raise UploadError("Nessun file caricato.", "No file uploaded.")
    gen = next((f for f in frames if {"SOURCE_KEY", "DC_POWER"} <= set(f.columns)), None)
    wea = next((f for f in frames if "IRRADIATION" in f.columns), None)
    if gen is None:
        raise UploadError("Non trovo i dati di generazione: servono almeno le colonne "
                          "DATE_TIME, SOURCE_KEY (inverter) e DC_POWER.",
                          "No generation data found: at least the columns DATE_TIME, "
                          "SOURCE_KEY (inverter) and DC_POWER are needed.")
    if wea is None:
        raise UploadError("Non trovo i dati meteo: serve almeno la colonna IRRADIATION "
                          "(kW/m²) e, se disponibili, MODULE_TEMPERATURE e AMBIENT_TEMPERATURE.",
                          "No weather data found: at least the IRRADIATION column (kW/m²) is "
                          "needed, plus MODULE_TEMPERATURE and AMBIENT_TEMPERATURE if available.")
    for df in (gen, wea):
        if "DATE_TIME" not in df:
            raise UploadError("Manca la colonna con data e ora (DATE_TIME).",
                              "The date and time column (DATE_TIME) is missing.")
        try:
            df["DATE_TIME"] = parse_datetime(df["DATE_TIME"].astype(str))
        except (ValueError, TypeError):
            raise UploadError("Non riesco a leggere le date: usa il formato AAAA-MM-GG HH:MM "
                              "oppure GG-MM-AAAA HH:MM.",
                              "Cannot read the dates: use YYYY-MM-DD HH:MM or DD-MM-YYYY HH:MM.") from None
    gen = gen.copy()
    for c in GEN_COLS:
        if c not in gen:
            gen[c] = np.nan
    wea = wea.copy()
    for c in WEATHER_COLS:
        if c not in wea:
            wea[c] = np.nan
    if wea["IRRADIATION"].max() > 20:  # W/m² invece di kW/m²
        wea["IRRADIATION"] = wea["IRRADIATION"] / 1000
    gen["SOURCE_KEY"] = gen["SOURCE_KEY"].astype(str)
    gen = gen[GEN_COLS]
    wea = wea[WEATHER_COLS].groupby("DATE_TIME", as_index=False).mean()
    if gen["SOURCE_KEY"].nunique() < 3:
        raise UploadError("Servono almeno 3 inverter: le etichette si basano sul confronto tra inverter.",
                          "At least 3 inverters are needed: the labels come from comparing inverters.")
    return gen, wea


def _r(x, n=3):
    return None if x is None or pd.isna(x) else round(float(x), n)


def analyze_scada(gen: pd.DataFrame, wea: pd.DataFrame, name: str = "upload", lang: str = "it") -> dict:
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
    notes = []
    if n_days < 7:
        notes.append(f"The data cover {n_days} days: the recurrence features use up to 7 days of "
                     "history, so with less data the risk is estimated with less information." if lang == "en"
                     else f"I dati coprono {n_days} giorni: le feature di ricorrenza usano fino a 7 giorni "
                     "di storia, con meno dati il rischio è stimato con meno informazioni.")
    if k_note:
        notes.append(k_note)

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
            "raw_rows_generation", "n_inverters", "days", "dc_scale_factor_applied",
            "slots_missing_weather", "weather_slots_imputed_short_gap", "weather_slots_imputed_night",
            "generation_rows_filled_night_zero", "generation_rows_comm_loss_daylight",
            "clock_lag_best_slots", "total_yield_decreases"]},
        "plant_alerts": plant_alerts,
        "inverters": inverters,
        "heatmap": heat,
        "plant_series": plant_series,
        "csv": csv,
        "model_version": models["version"],
    }
