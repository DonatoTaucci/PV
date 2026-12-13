"""Testi fissi del sito (confronto con la letteratura, esempi di descrizioni), in italiano e in inglese."""

# I valori sono quelli riportati negli articoli; quelli segnati come "da verificare"
# vanno ricontrollati sul testo originale prima della consegna della tesi.
LITERATURE = [
    {"work": "Ibrahim et al., Energies 15(3):1082, 2022",
     "task": {"it": "rilevazione di anomalie con AE-LSTM, Prophet e Isolation Forest (dataset Kaggle, da verificare)",
              "en": "anomaly detection with AE-LSTM, Prophet and Isolation Forest (Kaggle dataset, to be checked)"},
     "result": {"it": "accuratezza > 97 %", "en": "accuracy > 97 %"},
     "difference": {"it": "stesso impianto e accuratezza come metrica: con il 95 % di istanti normali "
                          "un modello che dice sempre 'normale' supera già il 95 %",
                    "en": "same plant and accuracy as the metric: with 95 % normal slots a model that "
                          "always says 'normal' already scores above 95 %"}},
    {"work": "Kalra et al., Electricity 5(3), 2024",
     "task": {"it": "previsione della potenza e rilevazione di guasti (dataset da verificare)",
              "en": "power forecasting and fault detection (dataset to be checked)"},
     "result": {"it": "R² = 0.95", "en": "R² = 0.95"},
     "difference": {"it": "confrontabile con il gemello digitale di questo lavoro, non con la previsione dei guasti",
                    "en": "comparable with the digital twin of this work, not with fault forecasting"}},
    {"work": {"it": "Notebook pubblici sullo stesso dataset", "en": "Public notebooks on the same dataset"},
     "task": {"it": "regressione di DC_POWER sull'impianto 1", "en": "DC_POWER regression on plant 1"},
     "result": {"it": "R² ≈ 0.99", "en": "R² ≈ 0.99"},
     "difference": {"it": "split casuale (istanti vicini tra train e test) e scala DC dell'impianto 1 non corretta",
                    "en": "random split (neighbouring slots in train and test) and uncorrected DC scale of plant 1"}},
    {"work": "Bommes et al., arXiv:2112.02922, 2022",
     "task": {"it": "immagini IR, addestramento su un impianto e test su un altro",
              "en": "IR images, trained on one plant and tested on another"},
     "result": {"it": "AUROC 73–97 % su 9 coppie di impianti", "en": "AUROC 73–97 % over 9 plant pairs"},
     "difference": {"it": "dati diversi, ma stessa prova tra impianti: anche lì il risultato cambia molto con la coppia",
                    "en": "different data, but the same cross-plant test: there too the result depends a lot on the pair"}},
    {"work": {"it": "Feng et al., SunDown, ACM TCPS 2021 (autori da verificare)",
              "en": "Feng et al., SunDown, ACM TCPS 2021 (authors to be checked)"},
     "task": {"it": "rilevazione di guasti per pannello confrontando pannelli vicini",
              "en": "per-panel fault detection by comparing neighbouring panels"},
     "result": {"it": "99 % su guasti singoli", "en": "99 % on single faults"},
     "difference": {"it": "stessa idea del confronto tra pari, ma per riconoscere guasti in corso, non per prevederli",
                    "en": "same peer-comparison idea, but to recognise ongoing faults, not to forecast them"}},
    {"work": {"it": "Livera et al., Renewable Energy, 2019 (da verificare)",
              "en": "Livera et al., Renewable Energy, 2019 (to be checked)"},
     "task": {"it": "rassegna dei metodi di diagnosi basati sui dati di prestazione",
              "en": "review of diagnosis methods based on performance data"},
     "result": {"it": "—", "en": "—"},
     "difference": {"it": "inquadramento generale", "en": "general background"}},
]

SYMPTOM_EXAMPLES = {
    "it": [
        "L'inverter 7 si spegne tutti i giorni verso le 13 e sul display compare un allarme di isolamento.",
        "Da una settimana l'inverter 3 produce circa il 20 % in meno degli altri, soprattutto al mattino.",
        "Dallo SCADA mancano i dati di tre inverter da ieri pomeriggio, ma il contatore sembra regolare.",
        "Nelle ore più calde la potenza si appiattisce e la temperatura dei moduli supera i 65 °C.",
    ],
    "en": [
        "Inverter 7 shuts down every day around 1 pm and the display shows an insulation alarm.",
        "For a week inverter 3 has been producing about 20 % less than the others, mostly in the morning.",
        "Three inverters have had no data in the SCADA since yesterday afternoon, but the meter looks normal.",
        "In the hottest hours the power flattens out and the module temperature goes above 65 °C.",
    ],
}

# Risultati della versione 1 (validazione su una sola finestra, solo feature di base,
# random forest), per il confronto nella pagina dei risultati.
V1_RESULTS = {
    "P1": {"AP": 0.0824}, "P2": {"AP": 0.296},
    "P1+2": {"AP": 0.2377, "events": "36/59", "lead": 60, "false_alarms": 0.425},
    "P1_to_P2": {"AP": 0.1292}, "P2_to_P1": {"AP": 0.0221},
}
