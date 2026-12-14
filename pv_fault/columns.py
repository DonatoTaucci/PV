"""Riconoscimento delle colonne nei CSV caricati.

Ogni SCADA esporta con nomi suoi: "dc_power_kw", "P DC [W]", "Potenza_DC", "inverter_id",
"module_temp_c", ... Qui il nome viene spezzato in parole, si tolgono le unità di misura
(ricordandole, perché servono per convertire W in kW) e si assegna a ogni colonna il ruolo
più probabile con regole semplici e leggibili. L'utente vede l'assegnazione sul sito e la
può correggere a mano; in quel caso la scelta manuale vince sempre.
"""
from __future__ import annotations

import re

import pandas as pd

ROLES = ["DATE_TIME", "TIME_PART", "SOURCE_KEY", "DC_POWER", "AC_POWER", "IRRADIATION",
         "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE", "DAILY_YIELD", "TOTAL_YIELD", "STATUS"]
REQUIRED = ["DATE_TIME", "SOURCE_KEY", "DC_POWER"]

ROLE_LABELS = {
    "it": {"DATE_TIME": "data e ora", "TIME_PART": "ora (se separata dalla data)",
           "SOURCE_KEY": "identificativo inverter", "DC_POWER": "potenza DC",
           "AC_POWER": "potenza AC", "IRRADIATION": "irraggiamento", "MODULE_TEMPERATURE": "temperatura moduli",
           "AMBIENT_TEMPERATURE": "temperatura ambiente", "DAILY_YIELD": "energia del giorno",
           "TOTAL_YIELD": "energia totale", "STATUS": "stato inverter (solo confronto)",
           "": "non usata"},
    "en": {"DATE_TIME": "date and time", "TIME_PART": "time (if separate from the date)",
           "SOURCE_KEY": "inverter identifier", "DC_POWER": "DC power",
           "AC_POWER": "AC power", "IRRADIATION": "irradiation", "MODULE_TEMPERATURE": "module temperature",
           "AMBIENT_TEMPERATURE": "ambient temperature", "DAILY_YIELD": "daily energy",
           "TOTAL_YIELD": "total energy", "STATUS": "inverter status (comparison only)",
           "": "not used"},
}

# nomi già usati dal dataset Kaggle e dalla versione precedente del sito: corrispondenza sicura
EXACT = {
    "DATE_TIME": ["date_time", "datetime", "timestamp", "data_ora"],
    "SOURCE_KEY": ["source_key", "inverter", "inverter_id", "id_inverter", "inv_id"],
    "DC_POWER": ["dc_power", "p_dc", "pdc", "potenza_dc"],
    "AC_POWER": ["ac_power", "p_ac", "pac", "potenza_ac"],
    "DAILY_YIELD": ["daily_yield", "energia_giornaliera"],
    "TOTAL_YIELD": ["total_yield", "energia_totale"],
    "AMBIENT_TEMPERATURE": ["ambient_temperature", "t_amb", "tamb", "temperatura_ambiente"],
    "MODULE_TEMPERATURE": ["module_temperature", "t_mod", "tmod", "temperatura_moduli"],
    "IRRADIATION": ["irradiation", "irradiance", "irraggiamento", "ghi", "poa"],
}

# parole che indicano un'unità di misura in coda o in mezzo al nome
UNIT_WORDS = {"kw", "w", "mw", "kwh", "wh", "mwh", "c", "degc", "gradi", "v", "a", "pct", "percent",
              "wm2", "kwm2", "m2", "unit", "units"}

WORDS = {
    "time": {"timestamp", "datetime", "date", "time", "data", "ora", "orario", "tempo", "ts", "dt", "giorno"},
    "inverter": {"inverter", "inv", "source", "device", "dispositivo", "sn", "serial", "matricola"},
    "id": {"id", "key", "code", "codice", "name", "nome"},
    "power": {"power", "potenza", "p", "kw", "w", "mw"},
    "dc": {"dc", "cc", "pdc"},
    "ac": {"ac", "ca", "pac"},
    "irr": {"irradiation", "irradiance", "irraggiamento", "irradianza", "radiation", "radiazione", "ghi",
            "poa", "gti", "insolation", "solar", "sun", "g"},
    "temp": {"temp", "temperature", "temperatura", "t"},
    "module": {"module", "modulo", "moduli", "mod", "panel", "pannello", "pannelli", "cell", "cella", "pv", "back"},
    "ambient": {"ambient", "ambiente", "amb", "air", "aria", "outdoor", "esterna", "external", "ext"},
    "status": {"status", "stato", "state", "alarm", "allarme", "fault", "error", "errore", "event", "evento",
               "mode", "modo"},
    "energy": {"yield", "energy", "energia", "kwh", "wh", "mwh", "produzione"},
    "daily": {"daily", "day", "today", "giornaliera", "giorno", "oggi"},
    "total": {"total", "totale", "lifetime", "cumulative", "cumulata"},
    # grandezze che non sono nessuno dei ruoli: se compaiono, la colonna non è (per esempio) l'id dell'inverter
    "other": {"efficiency", "efficienza", "eff", "voltage", "tensione", "current", "corrente", "status",
              "stato", "state", "alarm", "allarme", "fault", "error", "errore", "frequency", "frequenza",
              "cos", "phi", "reactive", "reattiva"},
}


def words(name: str) -> list[str]:
    """'Module Temp [°C]' -> ['module', 'temp', 'c'];  'dcPowerKW' -> ['dc', 'power', 'kw']."""
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name).strip())  # camelCase
    s = s.lower().replace("°", "deg").replace("/", "_").replace("²", "2")
    return [w for w in re.split(r"[^a-z0-9]+", s) if w]


def unit_of(name: str) -> str | None:
    """Unità dichiarata nel nome della colonna, se c'è (solo quelle che richiedono una conversione)."""
    s = str(name).lower().replace("²", "2").replace(" ", "")
    if re.search(r"kw/?_?m\^?2|kwm2", s):
        return "kW/m2"
    if re.search(r"(?<![km])w/?_?m\^?2|(?<![km])wm2", s):
        return "W/m2"
    w = words(name)
    if "mw" in w:
        return "MW"
    if "kw" in w:
        return "kW"
    if "w" in w:
        return "W"
    return None


def _score(role: str, w: set[str], key: str) -> int:
    """Quanto la colonna somiglia al ruolo (0 = per niente)."""
    if key in EXACT.get(role, []):
        return 10
    core = w - UNIT_WORDS
    has = {k: bool(v & w) for k, v in WORDS.items()}
    if role == "DATE_TIME":
        return 4 if has["time"] and not has["power"] and not has["energy"] else 0
    if role == "SOURCE_KEY":
        if has["other"] or has["power"] or has["energy"] or has["temp"]:
            return 0
        if has["inverter"]:
            return 5 if has["id"] else 4
        return 1 if core <= WORDS["id"] and core else 0
    if role in ("DC_POWER", "AC_POWER"):
        side, opposite = ("dc", "ac") if role == "DC_POWER" else ("ac", "dc")
        if not has[side] or has[opposite] or has["other"] or has["energy"] or has["temp"]:
            return 0
        return 5 if has["power"] else 3
    if role == "IRRADIATION":
        return 5 if has["irr"] and not has["temp"] and not has["energy"] else 0
    if role in ("MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"):
        place = "module" if role == "MODULE_TEMPERATURE" else "ambient"
        if not (has["temp"] or {"tmod", "tamb", "tmodule", "tambient"} & w):
            return 0
        return 5 if has[place] else 0
    if role == "STATUS":
        return 4 if has["status"] and not (has["power"] or has["temp"] or has["energy"] or has["irr"]) else 0
    if role in ("DAILY_YIELD", "TOTAL_YIELD"):
        period = "daily" if role == "DAILY_YIELD" else "total"
        return 5 if has["energy"] and has[period] else 0
    return 0


def guess(columns: list[str]) -> dict[str, str]:
    """Assegna un ruolo alle colonne. Restituisce {colonna: ruolo} (ruolo "" = non usata)."""
    keys = {c: "_".join(words(c)) for c in columns}
    cand = []
    for c in columns:
        w = set(words(c))
        for role in ROLES:
            sc = _score(role, w, keys[c])
            if sc:
                cand.append((sc, -columns.index(c), c, role))
    out = {c: "" for c in columns}
    taken = set()
    for sc, _, c, role in sorted(cand, reverse=True):  # prima le corrispondenze più sicure
        if out[c] or role in taken:
            continue
        out[c] = role
        taken.add(role)
    # data e ora in due colonne separate ("Data", "Ora"): la seconda diventa TIME_PART
    date_col = next((c for c, r in out.items() if r == "DATE_TIME"), None)
    if date_col and {"data", "date", "giorno", "day"} & set(words(date_col)):
        hour = [c for c in columns if not out[c] and set(words(c)) & {"ora", "time", "hour", "orario"}
                and not WORDS["other"] & set(words(c))]
        if hour:
            out[hour[0]] = "TIME_PART"
    # una sola temperatura senza specificare quale: di solito è quella dei moduli
    if "MODULE_TEMPERATURE" not in taken:
        temps = [c for c in columns if not out[c] and WORDS["temp"] & set(words(c))
                 and not WORDS["other"] & set(words(c))]
        if len(temps) == 1:
            out[temps[0]] = "MODULE_TEMPERATURE"
    return out


def apply(df: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.DataFrame, list[dict]]:
    """Rinomina secondo `mapping` e converte le unità. Restituisce il DataFrame e le conversioni fatte."""
    conversions = []
    keep = {c: r for c, r in mapping.items() if r and c in df.columns}
    out = df[list(keep)].rename(columns=keep).copy()
    if "TIME_PART" in out and "DATE_TIME" in out:
        out["DATE_TIME"] = out["DATE_TIME"].astype(str).str.strip() + " " + out["TIME_PART"].astype(str).str.strip()
    out = out.drop(columns=["TIME_PART"], errors="ignore")
    for col, role in keep.items():
        unit = unit_of(col)
        if role in ("DC_POWER", "AC_POWER") and unit in ("W", "MW"):
            f = 1e-3 if unit == "W" else 1e3
            out[role] = pd.to_numeric(out[role], errors="coerce") * f
            conversions.append({"column": col, "from": unit, "to": "kW"})
        elif role in ("DAILY_YIELD", "TOTAL_YIELD"):
            pass  # contatori: usati solo come diagnostica, l'unità non conta
        elif role == "IRRADIATION" and unit == "W/m2":
            out[role] = pd.to_numeric(out[role], errors="coerce") / 1000
            conversions.append({"column": col, "from": "W/m²", "to": "kW/m²"})
    return out, conversions


def check_mapping(mapping: dict[str, str]) -> list[str]:
    """Ruoli assegnati a più di una colonna (la scelta manuale potrebbe averli duplicati)."""
    seen, dup = set(), []
    for r in mapping.values():
        if r and r in seen:
            dup.append(r)
        seen.add(r)
    return dup
