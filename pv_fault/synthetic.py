"""Dati SCADA simulati per provare il sito senza avere un impianto a disposizione.

Tre tipi:
- "normale": impianto sano. Sole con nuvole variabili, temperature plausibili, inverter che
  differiscono solo per la potenza nominale e per un po' di rumore di misura.
- "critico": lo stesso impianto con guasti inseriti apposta. Un inverter che si ferma più volte
  (anche alla fine dell'ultimo giorno), uno che perde gradualmente potenza (stringa scollegata o
  sporcamento), uno con buchi di comunicazione e uno che si ferma una volta sola. La colonna
  STATUS dice cosa è stato inserito, così si può confrontare con quello che trova il modello.
- "casuale": valori senza nessuna struttura fisica (potenze, irraggiamento e temperature estratti
  a caso). Serve a vedere come si comportano pulizia ed etichette su dati privi di senso.

Stesso seme -> stessi dati, così il file scaricato coincide con quello analizzato.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KINDS = ("normale", "critico", "casuale")
START = pd.Timestamp("2025-06-02")  # un lunedì qualsiasi d'estate


def _sun(times: pd.DatetimeIndex) -> np.ndarray:
    """Irraggiamento a cielo sereno (kW/m²): alba alle 6, tramonto alle 18:30, picco 1 kW/m²."""
    h = times.hour + times.minute / 60
    x = np.clip((h - 6.0) / 12.5, 0, 1)
    return np.sin(np.pi * x) ** 1.3


def _weather(times: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n_days = len(times) // 96
    clear = _sun(times)
    # nuvolosità: un livello per giorno più fluttuazioni lente (AR(1)) nella giornata
    level = np.repeat(rng.uniform(0.65, 1.0, n_days), 96)
    ar = np.zeros(len(times))
    for i in range(1, len(times)):
        ar[i] = 0.85 * ar[i - 1] + rng.normal(0, 0.06)
    irr = np.clip(clear * np.clip(level + ar, 0.15, 1.05), 0, None)
    h = times.hour + times.minute / 60
    amb = 26 + 6 * np.sin(np.pi * (h - 9) / 12) + np.repeat(rng.normal(0, 1.5, n_days), 96)
    mod = amb + 30 * irr + rng.normal(0, 0.8, len(times))
    return pd.DataFrame({"DATE_TIME": times, "IRRADIATION": irr.round(4),
                         "AMBIENT_TEMPERATURE": amb.round(2), "MODULE_TEMPERATURE": mod.round(2)})


def _healthy(times, weather, n_inv, rng) -> pd.DataFrame:
    rows = []
    for i in range(n_inv):
        cap = rng.uniform(1150, 1350)  # kW DC a 1 kW/m² e 25 °C
        g, tm = weather["IRRADIATION"].values, weather["MODULE_TEMPERATURE"].values
        dc = cap * g * (1 - 0.004 * (tm - 25)) * (1 + rng.normal(0, 0.015, len(times)))
        dc = np.clip(dc, 0, None)
        dc[g < 0.005] = 0.0
        ac = dc * rng.uniform(0.975, 0.985)
        rows.append(pd.DataFrame({"DATE_TIME": times, "SOURCE_KEY": f"INV-{i + 1:02d}",
                                  "DC_POWER": dc, "AC_POWER": ac, "STATUS": "NORMAL"}))
    return pd.concat(rows, ignore_index=True)


def _slots(times, day, start, end):
    """Maschera degli istanti del giorno `day` (0 = primo) tra le ore `start` e `end`."""
    d0 = times[0].normalize() + pd.Timedelta(days=day)
    return (times >= d0 + pd.Timedelta(hours=start)) & (times < d0 + pd.Timedelta(hours=end))


def _inject_faults(gen: pd.DataFrame, times, n_days: int, rng) -> pd.DataFrame:
    inv = sorted(gen["SOURCE_KEY"].unique())
    pick = rng.choice(inv, size=4, replace=False)
    trip_inv, degr_inv, comm_inv, once_inv = pick
    last = n_days - 1

    def rows(name, mask):
        return (gen["SOURCE_KEY"] == name) & np.tile(mask, len(inv))

    # 1) fermi ricorrenti, sempre più frequenti verso la fine; l'ultimo è in corso al tramonto
    for day in sorted(rng.choice(range(1, last), size=min(3, last - 1), replace=False)):
        s = rng.uniform(9.5, 14.5)
        m = rows(trip_inv, _slots(times, day, s, s + rng.uniform(0.75, 2.5)))
        gen.loc[m, ["DC_POWER", "AC_POWER"]] = 0.0
        gen.loc[m, "STATUS"] = "FAULT"
    s = rng.uniform(11, 13)
    m = rows(trip_inv, _slots(times, last, s, s + 1.0)) | rows(trip_inv, _slots(times, last, 15.5, 24))
    gen.loc[m, ["DC_POWER", "AC_POWER"]] = 0.0
    gen.loc[m, "STATUS"] = "FAULT"

    # 2) perdita di potenza graduale negli ultimi giorni (fino a -45 %), senza allarme dell'inverter
    d0 = times[0].normalize() + pd.Timedelta(days=max(last - 2, 0))
    frac = np.clip((times - d0) / (times[-1] - d0), 0, 1)
    factor = np.tile(1 - 0.45 * np.asarray(frac), len(inv))
    m = gen["SOURCE_KEY"] == degr_inv
    gen.loc[m, ["DC_POWER", "AC_POWER"]] = gen.loc[m, ["DC_POWER", "AC_POWER"]].mul(factor[m.values], axis=0)

    # 3) buchi di comunicazione di 30-90 minuti in diversi giorni
    for day in rng.choice(range(n_days), size=min(4, n_days), replace=False):
        s = rng.uniform(8, 15)
        m = rows(comm_inv, _slots(times, day, s, s + rng.uniform(0.5, 1.5)))
        gen.loc[m, ["DC_POWER", "AC_POWER"]] = np.nan
        gen.loc[m, "STATUS"] = "COMM_FAIL"

    # 4) un fermo isolato con manutenzione
    day = int(rng.integers(0, last))
    s = rng.uniform(10, 13)
    m = rows(once_inv, _slots(times, day, s, s + 2.0))
    gen.loc[m, ["DC_POWER", "AC_POWER"]] = 0.0
    gen.loc[m, "STATUS"] = "MAINT"
    return gen


def _random(times, n_inv, rng) -> pd.DataFrame:
    n = len(times)
    rows = []
    for i in range(n_inv):
        dc = rng.uniform(0, 1400, n)
        rows.append(pd.DataFrame({
            "DATE_TIME": times, "SOURCE_KEY": f"INV-{i + 1:02d}", "DC_POWER": dc,
            "AC_POWER": dc * rng.uniform(0.9, 1.0, n), "IRRADIATION": rng.uniform(0, 1.1, n),
            "AMBIENT_TEMPERATURE": rng.uniform(10, 40, n), "MODULE_TEMPERATURE": rng.uniform(10, 70, n),
            "STATUS": rng.choice(["NORMAL", "FAULT", "COMM_FAIL"], n, p=[0.9, 0.06, 0.04])}))
    df = pd.concat(rows, ignore_index=True)
    # qualche valore mancante sparso
    holes = rng.random(len(df)) < 0.03
    df.loc[holes, ["DC_POWER", "AC_POWER"]] = np.nan
    return df


def generate(kind: str = "normale", seed: int = 0, days: int = 7, n_inv: int = 12) -> pd.DataFrame:
    """Un unico CSV con generazione e meteo insieme, nello stesso formato del file di esempio."""
    if kind not in KINDS:
        raise ValueError(f"tipo sconosciuto: {kind}")
    rng = np.random.default_rng(seed)
    if kind == "casuale":
        days, n_inv = int(rng.integers(3, 8)), int(rng.integers(4, 17))
    times = pd.date_range(START, periods=96 * days, freq="15min")
    if kind == "casuale":
        df = _random(times, n_inv, rng)
    else:
        weather = _weather(times, rng)
        gen = _healthy(times, weather, n_inv, rng)
        if kind == "critico":
            gen = _inject_faults(gen, times, days, rng)
        df = gen.merge(weather, on="DATE_TIME")
    df = df.sort_values(["DATE_TIME", "SOURCE_KEY"]).reset_index(drop=True)
    df["DATE_TIME"] = df["DATE_TIME"].dt.strftime("%Y-%m-%d %H:%M")
    for c in ["DC_POWER", "AC_POWER"]:
        df[c] = df[c].round(3)
    return df[["DATE_TIME", "SOURCE_KEY", "DC_POWER", "AC_POWER", "IRRADIATION",
               "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "STATUS"]]


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()
