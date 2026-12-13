"""Cause probabili e controlli consigliati per ogni tipo di guasto, in italiano e in inglese.

analyze_description() riconosce i sintomi in una descrizione libera (italiana o inglese)
con delle espressioni regolari; è la modalità usata dal sito quando non è configurato un
modello linguistico (vedi assistant.py).
"""
from __future__ import annotations

import re
import unicodedata

KNOWLEDGE_BASE = {
    "NORMALE": {
        "title": "Funzionamento normale",
        "causes": [],
        "actions": ["Nessuna azione: proseguire con la manutenzione programmata."],
    },
    "SOTTOPRESTAZIONE": {
        "title": "Sottoprestazione rispetto agli inverter vicini",
        "causes": [
            "sporcamento (polvere) dei moduli collegati all'inverter",
            "ombreggiamento parziale (vegetazione, strutture)",
            "stringa aperta o fusibile di stringa interrotto",
            "degrado / hot-spot / PID sui moduli",
            "derating termico dell'inverter (ventilazione insufficiente)",
        ],
        "actions": [
            "Confrontare le correnti di stringa dell'inverter: una stringa a 0 A indica fusibile o connettore guasto.",
            "Ispezione visiva e, se il calo è graduale su più giorni, pianificare il lavaggio dei moduli.",
            "Termografia IR dei moduli per individuare hot-spot o diodi di bypass guasti.",
            "Se il calo avviene nelle ore più calde: controllare ventole e filtri dell'inverter.",
        ],
    },
    "INVERTER_FERMO": {
        "title": "Inverter fermo / scatto (trip)",
        "causes": [
            "protezione per guasto di isolamento (dispersione verso terra)",
            "sovratensione o sovratemperatura dell'inverter",
            "intervento di protezioni lato rete (tensione/frequenza fuori soglia)",
            "guasto interno (IGBT, scheda di controllo)",
        ],
        "actions": [
            "Leggere il codice di allarme dell'inverter dal portale/SCADA.",
            "Misurare la resistenza di isolamento delle stringhe (Riso) prima del riarmo.",
            "Verificare interruttori/sezionatori lato DC e AC e lo stato della rete.",
            "Se gli scatti sono ricorrenti alla stessa ora: controllare temperatura e tensione di rete.",
        ],
    },
    "PERDITA_COMUNICAZIONE": {
        "title": "Perdita di comunicazione / dati",
        "causes": [
            "datalogger o router in blocco",
            "cavo RS485/Modbus o switch di rete guasto",
            "alimentazione ausiliaria assente",
        ],
        "actions": [
            "Verificare alimentazione e stato del datalogger; riavvio da remoto se possibile.",
            "Controllare la catena di comunicazione (RS485/Ethernet) dell'inverter interessato.",
            "Attenzione: l'inverter potrebbe produrre regolarmente; confrontare con il contatore fiscale.",
        ],
    },
    "SENSORE_METEO": {
        "title": "Sensore meteo sospetto",
        "causes": ["piranometro sporco, disallineato o guasto", "sensore di temperatura staccato dal modulo"],
        "actions": ["Pulire e verificare l'allineamento del piranometro; confrontare con dati satellitari."],
    },
    "STRESS_TERMICO": {
        "title": "Temperatura dei moduli anomala",
        "causes": ["scarsa ventilazione dei moduli", "sensore di temperatura mal posizionato"],
        "actions": ["Verificare il fissaggio del sensore; valutare impatto sul rendimento (~-0,4 %/°C)."],
    },
}

KNOWLEDGE_BASE_EN = {
    "NORMALE": {
        "title": "Normal operation",
        "causes": [],
        "actions": ["No action: continue with scheduled maintenance."],
    },
    "SOTTOPRESTAZIONE": {
        "title": "Underperformance compared with neighbouring inverters",
        "causes": [
            "soiling (dust) on the modules connected to the inverter",
            "partial shading (vegetation, structures)",
            "open string or blown string fuse",
            "module degradation / hot spots / PID",
            "thermal derating of the inverter (poor ventilation)",
        ],
        "actions": [
            "Compare the string currents of the inverter: a string at 0 A points to a faulty fuse or connector.",
            "Visual inspection and, if the loss builds up over several days, schedule module cleaning.",
            "IR thermography of the modules to find hot spots or failed bypass diodes.",
            "If the loss happens in the hottest hours: check the inverter fans and filters.",
        ],
    },
    "INVERTER_FERMO": {
        "title": "Inverter stopped / trip",
        "causes": [
            "insulation fault protection (ground leakage)",
            "inverter overvoltage or overtemperature",
            "grid protection tripping (voltage/frequency out of range)",
            "internal fault (IGBT, control board)",
        ],
        "actions": [
            "Read the inverter alarm code from the portal/SCADA.",
            "Measure the insulation resistance of the strings (Riso) before resetting.",
            "Check DC and AC breakers/disconnectors and the grid status.",
            "If the trips recur at the same time of day: check temperature and grid voltage.",
        ],
    },
    "PERDITA_COMUNICAZIONE": {
        "title": "Communication / data loss",
        "causes": [
            "datalogger or router frozen",
            "faulty RS485/Modbus cable or network switch",
            "no auxiliary power supply",
        ],
        "actions": [
            "Check power and status of the datalogger; restart it remotely if possible.",
            "Check the communication chain (RS485/Ethernet) of the affected inverter.",
            "Note: the inverter may still be producing; compare with the revenue meter.",
        ],
    },
    "SENSORE_METEO": {
        "title": "Suspicious weather sensor",
        "causes": ["pyranometer dirty, misaligned or faulty", "temperature sensor detached from the module"],
        "actions": ["Clean the pyranometer and check its alignment; compare with satellite data."],
    },
    "STRESS_TERMICO": {
        "title": "Abnormal module temperature",
        "causes": ["poor module ventilation", "badly placed temperature sensor"],
        "actions": ["Check how the sensor is mounted; estimate the effect on yield (~-0.4 %/°C)."],
    },
}


def knowledge_base(lang: str = "it") -> dict:
    return KNOWLEDGE_BASE_EN if lang == "en" else KNOWLEDGE_BASE


# parole chiave -> (categoria, peso). Il testo viene normalizzato senza accenti.
# Ogni riga contiene le forme italiane e quelle inglesi.
KEYWORDS = {
    "INVERTER_FERMO": [
        (r"\b(spento|spenta|spegn\w*|fermo|ferma|si ferma|bloccat\w*|si blocca|trip\w*|scatt\w*|"
         r"shut\w* (down|off)|switch\w* off|turns? off|stopp?\w*|down|offline inverter)\b", 2),
        (r"non produce|produzione (a )?zero|potenza (a )?zero|0 ?kw|not producing|no (output|production|power)|"
         r"zero (output|power|production)", 3),
        (r"isolamento|dispersion\w*|guasto a terra|ground fault|riso|insulation|earth fault|leakage", 3),
        (r"allarme|errore|codice|alarm|error|fault code", 1),
        (r"sovratension\w*|rete|frequenza|overvoltage|grid|frequency", 1),
    ],
    "SOTTOPRESTAZIONE": [
        (r"produce meno|calo|cala|ridott\w*|bass\w* (resa|produzione)|sottoprestazion\w*|rende meno|"
         r"produc\w* less|less than|lower (output|yield|production)|low (output|yield)|drop\w*|"
         r"reduc\w*|underperform\w*", 3),
        (r"sporc\w*|polvere|sabbia|guano|lavaggio|soil\w*|dust\w*|dirt\w*|sand|bird droppings|cleaning", 2),
        (r"ombr\w*|vegetazion\w*|alberi|shad\w*|vegetation|trees?", 2),
        (r"stringa|fusibil\w*|connettor\w*|mc4|string|fuses?|connectors?", 2),
        (r"hot.?spot|degrad\w*|pid|microcrack|diodo|diode", 2),
    ],
    "PERDITA_COMUNICAZIONE": [
        (r"nessun dato|dati mancant\w*|mancano i dati|buchi|comunicazion\w*|offline|non comunica|"
         r"no data|missing data|data (is |are )?missing|data gaps?|communication|not communicating", 3),
        (r"datalogger|modbus|rs.?485|router|scada non", 2),
    ],
    "STRESS_TERMICO": [
        (r"surriscald\w*|temperatura (alta|elevata)|troppo cald\w*|ventol\w*|derating|overheat\w*|"
         r"high temperature|too hot|fans?", 2),
    ],
    "SENSORE_METEO": [
        (r"sensore|piranometro|irraggiamento (strano|anomalo|sbagliato)|sensor|pyranometer|"
         r"irradiance (looks )?(wrong|odd|strange)", 2),
    ],
}


def _normalize(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in t if not unicodedata.combining(ch))


def analyze_description(text: str, lang: str = "it") -> list[dict]:
    """Restituisce le ipotesi ordinate per punteggio con cause e azioni."""
    t = _normalize(text)
    kb = knowledge_base(lang)
    results = []
    for cat, patterns in KEYWORDS.items():
        score, hits = 0, []
        for pat, w in patterns:
            m = re.search(pat, t)
            if m:
                score += w
                hits.append(m.group(0))
        if score:
            results.append({"category": cat, "score": score, "matched": hits, **kb[cat]})
    results.sort(key=lambda r: -r["score"])
    total = sum(r["score"] for r in results) or 1
    for r in results:
        r["confidence"] = round(r["score"] / total, 2)
    # indizi temporali utili per la diagnosi
    if results and re.search(r"(ore|orario) (centrali|piu calde)|mezzogiorno|pomeriggio|"
                             r"midday|noon|afternoon|hottest hours", t):
        results[0]["note"] = ("The problem appears in the hottest hours: consider thermal derating "
                              "or grid overvoltage." if lang == "en" else
                              "Il problema compare nelle ore più calde: considerare derating termico "
                              "o sovratensione di rete.")
    return results


SAFETY = (r"arco|scintill\w*|odore di bruciat\w*|bruciat\w*|fumo|isolamento|dispersion\w*|"
          r"guasto a terra|ground fault|riso|\barc\w*|spark\w*|burn\w*|smoke|insulation|earth fault|leakage")


def safety_note(text: str, lang: str = "it") -> str | None:
    if not re.search(SAFETY, _normalize(text)):
        return None
    if lang == "en":
        return ("Possible electrical hazard: do not reset the inverter before measuring the insulation "
                "of the strings; if there is a burning smell or arcing, isolate the DC side and only let "
                "qualified staff work on it.")
    return ("Possibile rischio elettrico: non riarmare l'inverter prima di aver misurato "
            "l'isolamento delle stringhe; in caso di odore di bruciato o archi sezionare "
            "il lato DC e intervenire solo con personale abilitato.")


def recommend(category: str, lang: str = "it") -> dict:
    kb = knowledge_base(lang)
    return kb.get(category, kb["NORMALE"])
