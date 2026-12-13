"""Nomi leggibili di classi, gruppi di feature e modelli, in italiano e in inglese.

Nel codice e nei file di risultati restano i codici (INVERTER_FERMO, ricorrenza_7g, ...);
queste funzioni servono solo per figure e pagine del sito.
"""
from __future__ import annotations

CLASS_CODES = {0: "NORMALE", 1: "SOTTOPRESTAZIONE", 2: "INVERTER_FERMO", 3: "PERDITA_COMUNICAZIONE"}

CLASS_LABELS = {
    "it": {"NORMALE": "normale", "SOTTOPRESTAZIONE": "sottoprestazione",
           "INVERTER_FERMO": "inverter fermo", "PERDITA_COMUNICAZIONE": "perdita comunicazione"},
    "en": {"NORMALE": "normal", "SOTTOPRESTAZIONE": "underperformance",
           "INVERTER_FERMO": "inverter trip", "PERDITA_COMUNICAZIONE": "data loss"},
}

# nelle figure si usano le sigle in maiuscolo, come nel resto della tesi
CLASS_TAGS_EN = {"NORMALE": "NORMAL", "SOTTOPRESTAZIONE": "UNDERPERFORMANCE",
                 "INVERTER_FERMO": "INVERTER_TRIP", "PERDITA_COMUNICAZIONE": "DATA_LOSS"}

GROUP_LABELS = {
    "it": {"base": "base", "ricorrenza_7g": "ricorrenza 7 giorni", "ricorrenza_impianto": "ricorrenza impianto",
           "ricorrenza_3g": "ricorrenza 3 giorni", "ricorrenza_completa": "ricorrenza completa"},
    "en": {"base": "base", "ricorrenza_7g": "recurrence 7 days", "ricorrenza_impianto": "recurrence plant",
           "ricorrenza_3g": "recurrence 3 days", "ricorrenza_completa": "recurrence all"},
}

_MODEL_WORDS = {
    "it": [("euristica_1-r_peer_1h", "regola 1 − r_peer 1h"), ("logistica", "logistica"),
           ("random_forest", "random forest"), ("extra_trees", "extra trees"), ("ibrido_", "ibrido "),
           ("_bil", " bilanciato"), ("_", " "), ("r peer", "r_peer")],
    "en": [("euristica_1-r_peer_1h", "rule 1 − r_peer 1h"), ("logistica", "logistic"),
           ("random_forest", "random forest"), ("extra_trees", "extra trees"), ("ibrido_fisico", "hybrid physical"),
           ("fisico", "physical"), ("_bil", " balanced"), ("_", " "), ("r peer", "r_peer")],
}


def class_label(code, lang: str = "it") -> str:
    code = CLASS_CODES.get(code, code)
    return CLASS_LABELS.get(lang, CLASS_LABELS["it"]).get(code, str(code))


def class_tag(code, lang: str = "it") -> str:
    code = CLASS_CODES.get(code, code)
    return CLASS_TAGS_EN.get(code, code) if lang == "en" else code


def group_label(name: str, lang: str = "it") -> str:
    return GROUP_LABELS.get(lang, GROUP_LABELS["it"]).get(name, name.replace("_", " "))


def model_label(name: str, lang: str = "it") -> str:
    for a, b in _MODEL_WORDS.get(lang, _MODEL_WORDS["it"]):
        name = name.replace(a, b)
    return name
