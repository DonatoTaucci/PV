"""Testi fissi del sito (confronto con la letteratura, esempi di descrizioni)."""

# I valori sono quelli riportati negli articoli; quelli segnati come "da verificare"
# vanno ricontrollati sul testo originale prima della consegna della tesi.
LITERATURE = [
    {"work": "Ibrahim et al., Energies 15(3):1082, 2022",
     "task": "rilevazione di anomalie con AE-LSTM, Prophet e Isolation Forest (dataset Kaggle, da verificare)",
     "result": "accuratezza > 97 %",
     "difference": "stesso impianto e accuratezza come metrica: con il 95 % di istanti normali "
                   "un modello che dice sempre 'normale' supera già il 95 %"},
    {"work": "Kalra et al., Electricity 5(3), 2024",
     "task": "previsione della potenza e rilevazione di guasti (dataset da verificare)",
     "result": "R² = 0.95",
     "difference": "confrontabile con il gemello digitale di questo lavoro, non con la previsione dei guasti"},
    {"work": "Notebook pubblici sullo stesso dataset",
     "task": "regressione di DC_POWER sull'impianto 1",
     "result": "R² ≈ 0.99",
     "difference": "split casuale (istanti vicini tra train e test) e scala DC dell'impianto 1 non corretta"},
    {"work": "Bommes et al., arXiv:2112.02922, 2022",
     "task": "immagini IR, addestramento su un impianto e test su un altro",
     "result": "AUROC 73–97 % su 9 coppie di impianti",
     "difference": "dati diversi, ma stessa prova tra impianti: anche lì il risultato cambia molto con la coppia"},
    {"work": "Feng et al., SunDown, ACM TCPS 2021 (autori da verificare)",
     "task": "rilevazione di guasti per pannello confrontando pannelli vicini",
     "result": "99 % su guasti singoli",
     "difference": "stessa idea del confronto tra pari, ma per riconoscere guasti in corso, non per prevederli"},
    {"work": "Livera et al., Renewable Energy, 2019 (da verificare)",
     "task": "rassegna dei metodi di diagnosi basati sui dati di prestazione",
     "result": "—",
     "difference": "inquadramento generale"},
]

SYMPTOM_EXAMPLES = [
    "L'inverter 7 si spegne tutti i giorni verso le 13 e sul display compare un allarme di isolamento.",
    "Da una settimana l'inverter 3 produce circa il 20 % in meno degli altri, soprattutto al mattino.",
    "Dallo SCADA mancano i dati di tre inverter da ieri pomeriggio, ma il contatore sembra regolare.",
    "Nelle ore più calde la potenza si appiattisce e la temperatura dei moduli supera i 65 °C.",
]

# Risultati della versione 1 (validazione su una sola finestra, solo feature di base,
# random forest), per il confronto nella pagina dei risultati.
V1_RESULTS = {
    "P1": {"AP": 0.0824}, "P2": {"AP": 0.296},
    "P1+2": {"AP": 0.2377, "events": "36/59", "lead": 60, "false_alarms": 0.425},
    "P1_to_P2": {"AP": 0.1292}, "P2_to_P1": {"AP": 0.0221},
}
