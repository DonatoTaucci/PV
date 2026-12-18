# PV Fault

Progetto di tesi sulla previsione di guasti negli impianti fotovoltaici a partire dai dati SCADA.

Per ogni inverter che funziona normalmente il modello stima la probabilità che entro due ore si fermi
o renda meno degli inverter vicini. Gli inverter già in guasto vengono riconosciuti da regole di
diagnosi. A ogni allarme sono associate le cause più probabili e i controlli da fare.

I dati sono quelli di [Solar Power Generation Data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)
(Kaggle): due impianti in India, 22 inverter ciascuno, 34 giorni con campionamento a 15 minuti.
I CSV originali sono in `data/raw/`.

## Il sito

| Pagina | Cosa fa |
|---|---|
| Panoramica | riassunto del progetto e dei risultati sul test |
| Analizza dati | si caricano i CSV di un impianto (generazione + meteo, oppure un file unico) e si ottengono stato e rischio a 2 ore di ogni inverter, mappa del rischio della giornata, confronto con la potenza attesa e azioni consigliate. Al posto dei propri file si possono usare i dati reali di esempio (`data/sample/`) oppure un impianto simulato: sano, con guasti inseriti o con valori casuali |
| Descrivi un problema | si descrivono a parole i sintomi e il sito propone le ipotesi di guasto e i controlli da fare |
| Esplora | predizioni sul periodo di test, inverter per inverter e giorno per giorno |
| Risultati | metriche di validazione e test, confronto tra impianti, confronto con la prima versione |
| Metodo | pulizia dei dati, etichette, protocollo, scelta delle metriche, confronto con altri lavori |

### File caricati

I CSV non devono avere i nomi di colonna del dataset Kaggle. `pv_fault/columns.py` riconosce le colonne
dai nomi (per esempio `timestamp`, `inverter_id`, `dc_power_kw`, `Potenza DC [W]`, `module_temp_c`, data e
ora in due colonne separate), unità comprese, e il sito mostra l'assegnazione in una tabella che si può
correggere a mano prima di avviare l'analisi. Prima della pulizia vengono poi gestiti i casi che il dataset
Kaggle non ha:

- campionamento da 5 a 60 minuti, riportato a 15 (ogni misura vale per tutto il suo intervallo);
- potenza DC su una scala sbagliata solo in alcune righe o per un solo inverter (W invece di kW), trovata
  dal rapporto con la potenza AC;
- irraggiamento mancante, stimato dalla produzione degli inverter (75° percentile della potenza
  normalizzata); le temperature mancanti sono stimate dall'irraggiamento;
- una colonna di stato dell'inverter (`status_code`, `stato`, ...) non entra nel modello ma viene
  confrontata con le etichette assegnate.

I dati simulati (`pv_fault/synthetic.py`) sono di tre tipi: impianto sano, impianto con guasti (fermi
ricorrenti, perdita di potenza graduale, buchi di comunicazione, una manutenzione) e valori casuali senza
struttura fisica. Lo stesso seme dà gli stessi dati, quindi il file analizzato si può riscaricare.

Il sito è in italiano e in inglese: la lingua si cambia con il pulsante IT/EN in alto (oppure con
`?lang=en`) e resta salvata in un cookie. Le figure in inglese sono in `results/figures/en/`; le descrizioni
dei problemi possono essere scritte in tutte e due le lingue.

La pagina "Descrivi un problema" funziona sempre con regole a parole chiave. Se sul server sono
impostate le variabili `ANTHROPIC_API_KEY` (la chiave API) e `PV_LLM_MODEL` (il nome del modello, uno
di quelli elencati nella documentazione dell'API), usa anche un modello linguistico, che restituisce le
ipotesi in un formato fisso (categoria, plausibilità, motivazione, controlli). Se la chiamata fallisce
si torna alle regole.

## Avvio rapido

```bash
pip install -r requirements.txt
python scripts/run_experiments.py     # addestramento, validazione e test (circa 4 minuti)
python webapp/app.py                  # sito su http://127.0.0.1:5000
```

Con `python scripts/run_experiments.py --fast` si salta l'analisi di sensibilità.

Il confronto esteso con altri modelli (CatBoost, XGBoost, Isolation Forest, autoencoder LSTM) usa lo
stesso split, le stesse feature e le stesse metriche e non cambia il modello finale:

```bash
pip install -r requirements-experiments.txt
python scripts/benchmark_models.py    # circa 12 minuti su 2 core -> results/benchmark.json
```

Lo script rigenera:

- `results/summary.md`: tutte le tabelle dei risultati;
- `results/metrics.json`: le stesse metriche in formato leggibile da programma;
- `results/cleaning_report_plant*.json`: i numeri della pulizia dei dati;
- `results/figures/`: le figure;
- `results/predictions/`: le predizioni sul test, usate dalla pagina Esplora;
- `models/`: il modello finale e la sua scheda (`model_card.json`).

## Struttura

```
pv_fault/
  config.py          percorsi, soglie, finestre di validazione
  data_cleaning.py   lettura dei CSV, griglia a 15 min, dati mancanti, controlli fisici
  labeling.py        etichette di guasto (confronto tra inverter) e diagnosi d'impianto
  features.py        feature di previsione, comprese le ricorrenze dei giorni precedenti
  models.py          gemello digitale, classificatori candidati, calibrazione, sistema completo
  evaluation.py      metriche, soglia, metriche per evento, bootstrap
  pipeline.py        passaggi comuni e split temporale
  plots.py           figure
  recommendations.py cause e controlli per tipo di guasto
  assistant.py       ipotesi di guasto da una descrizione testuale
  columns.py         riconoscimento delle colonne dei CSV caricati
  inference.py       applicazione del modello ai CSV caricati sul sito
  synthetic.py       dati SCADA simulati (sano, con guasti, casuali)
main.py              punto d'ingresso per Vercel
vendor/libgomp.so.1  libreria OpenMP per LightGBM, che manca nel runtime di Vercel
scripts/run_experiments.py
scripts/benchmark_models.py   confronto esteso dei modelli (stesso protocollo)
webapp/
  app.py             rotte Flask
  content.py         testi fissi (letteratura, esempi)
  templates/, static/
docs/
  relazione.md                  metodo e risultati (versione attuale)
  relazione_v1.md               relazione della prima versione del modello
  bozza_risposte_professore.md  prima bozza delle risposte su pulizia, metrica e letteratura (beta)
```

## Metodo in breve

1. Pulizia: griglia completa timestamp × inverter, correzione della scala di DC_POWER dell'impianto 1,
   imputazione solo dove è giustificata (notte, buchi meteo fino a un'ora), verifica che meteo e
   produzione siano sincronizzati.
2. Etichette: il dataset non ne ha. Ogni inverter viene confrontato con la mediana degli altri nello
   stesso istante (`r_peer`). Le classi sono NORMALE, SOTTOPRESTAZIONE, INVERTER_FERMO e PERDITA_COMUNICAZIONE.
3. Gemello digitale: potenza attesa da irraggiamento, temperatura dei moduli e ora.
4. Classificatore: stima l'insorgenza di un guasto nelle due ore successive. Gruppi di feature e
   classificatore (17 candidati tra regressione logistica, random forest, extra trees e LightGBM) sono
   scelti con due finestre di validazione in avanti; la probabilità è calibrata e la soglia è
   fissata sulla validazione.
5. Valutazione: test sugli ultimi 7 giorni e test tra impianti (addestramento su uno, prova sull'altro).

Dettagli e risultati in `docs/relazione.md`.

## Deploy

Il sito è pubblicato su Vercel, all'indirizzo https://pv-fault.vercel.app, e si aggiorna a ogni push su `main`.
Gira come funzione Python: il punto d'ingresso è `main.py`, le impostazioni sono in `vercel.json`
(durata massima 60 s, dati grezzi e documenti esclusi dal pacchetto). Due accorgimenti:

- il runtime non ha `libgomp`, che serve a LightGBM: `main.py` carica la copia in `vendor/`
  (presa dal wheel di scikit-learn, con il soname cambiato in `libgomp.so.1` tramite `patchelf`);
- le richieste non possono superare 4,5 MB, quindi il limite di caricamento è 4 MB e il browser
  comprime i CSV più grandi con gzip prima di inviarli.

Chiave e nome del modello linguistico, se servono, vanno aggiunti come variabili d'ambiente nelle
impostazioni del progetto su Vercel.

In alternativa resta la configurazione per Render (`render.yaml`, piano gratuito), con avvio tramite:

```bash
gunicorn --chdir webapp app:app --bind 0.0.0.0:$PORT
```

Su Render il limite di caricamento è 40 MB.

Le versioni in `requirements.txt` sono fissate perché il modello salvato va caricato con le stesse
versioni di scikit-learn e LightGBM usate per addestrarlo.
