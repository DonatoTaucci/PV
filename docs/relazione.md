# Previsione di guasti in impianti fotovoltaici

Questa relazione descrive il sistema nella versione 2: i dati, la pulizia, l'addestramento, la
validazione e il test del modello, e le differenze rispetto alla prima versione. Le tabelle complete sono in `results/summary.md` e si rigenerano
con `python scripts/run_experiments.py`.

## 1. Dati

Il dataset Kaggle "Solar Power Generation Data" contiene i dati di due impianti fotovoltaici in India
(dalla descrizione: vicino a Gandikota, Andhra Pradesh, e a Nasik, Maharashtra; non è indicato quale
sia l'impianto 1 e quale il 2) dal 15 maggio al 17 giugno 2020, con un campione ogni 15 minuti.
Per ogni impianto ci sono due file:

- generazione, per ciascuno dei 22 inverter: DC_POWER e AC_POWER in kW, DAILY_YIELD e TOTAL_YIELD in kWh;
- meteo, un solo sensore per impianto: temperatura ambiente, temperatura dei moduli e irraggiamento (kW/m²).

Il dataset non contiene etichette di guasto. Questa è la scelta di metodo più importante del lavoro
ed è descritta nella sezione 3.

## 2. Pulizia dei dati

| Problema | Impianto 1 | Impianto 2 | Come è stato trattato |
|---|---:|---:|---|
| Formato data | `dd-mm-YYYY HH:MM` | ISO | lettura con formato esplicito per ogni file, per non scambiare giorno e mese |
| Rapporto AC/DC mediano | 0.098 | 0.978 | DC_POWER dell'impianto 1 moltiplicato per 0.1: un rendimento del 10 % non è fisicamente possibile |
| Istanti senza alcun dato di generazione (su 3264) | 106 | 5 | griglia completa timestamp × inverter (71 808 righe per impianto) |
| Istanti meteo mancanti | 82 | 5 | irraggiamento a 0 di notte; interpolazione solo per buchi fino a 1 ora; 27 istanti dell'impianto 1 restano mancanti e sono esclusi |
| Istanti presenti solo in uno dei due file | 1 + 25 | 0 | unione esatta sulla griglia comune |
| Sfasamento tra meteo e produzione | lag 0 (corr. 0.995) | lag 0 (corr. 0.912) | nessuna correzione; il controllo resta nel codice |
| Record di inverter mancanti di notte | 2 165 | 1 868 | potenza a 0 |
| Record di inverter mancanti di giorno | 865 | 2 242 | nessuna imputazione: diventano PERDITA_COMUNICAZIONE (nell'impianto 2 quattro inverter mancano per circa 9 giorni) |
| TOTAL_YIELD che diminuisce | 0 | 1 161 | contatori esclusi dalle feature |
| DC = 0 con irraggiamento ≥ 0.1 kW/m² | 63 | 3 774 | non è un errore nei dati ma il guasto da prevedere |

La potenza istantanea è coerente con l'energia: l'incremento di DAILY_YIELD in 15 minuti vale circa
0.99 volte AC_POWER × 0.25 h. I contatori cumulativi, invece, non sono affidabili.

![Completezza dei dati](../results/figures/fig1_completezza_dati.png)

Per confrontare impianti di taglia diversa, la potenza è divisa per `k`, cioè la potenza tipica di un
inverter per unità di irraggiamento (95° percentile di DC/irraggiamento con sole pieno, mediana tra
gli inverter). Si ottiene k = 1551 per l'impianto 1 e k = 1583 per l'impianto 2. Il valore si stima
dai dati del nuovo impianto e non richiede etichette.

## 3. Etichette

Ogni inverter viene confrontato con la mediana degli inverter attivi dello stesso impianto nello stesso
istante:

r_peer = DC dell'inverter / mediana DC degli inverter attivi

- INVERTER_FERMO: r_peer < 0.02 per almeno 30 minuti;
- SOTTOPRESTAZIONE: 0.02 ≤ r_peer < 0.80 per almeno 45 minuti (la durata minima evita di scambiare
  per guasto una nuvola che copre solo una parte del campo);
- PERDITA_COMUNICAZIONE: record mancante di giorno.

Le regole non usano il sensore di irraggiamento né il modello che viene valutato. Il limite è che un
calo comune a tutti gli inverter non viene etichettato.

| Istanti diurni per classe | Impianto 1 | Impianto 2 |
|---|---:|---:|
| NORMALE | 30 653 | 24 828 |
| SOTTOPRESTAZIONE | 9 | 370 |
| INVERTER_FERMO | 60 | 3 620 |
| PERDITA_COMUNICAZIONE | 865 | 2 242 |

I due impianti sono molto diversi. L'impianto 1 è quasi privo di guasti elettrici (0.2 % degli istanti),
l'impianto 2 ne ha il 13 %. Questo pesa molto sui test tra impianti.


## 4. Modello

Il sistema ha due parti.

1. Lo stato attuale di ogni inverter viene dalle regole della sezione 3. Se un inverter è già in
   guasto, la previsione a 2 ore è che resti in quello stato.
2. Per gli inverter in stato normale, un classificatore stima la probabilità che nelle 2 ore successive
   compaia una SOTTOPRESTAZIONE o un INVERTER_FERMO (insorgenza di un guasto elettrico). Sopra una
   soglia si genera un allarme. La perdita di comunicazione non viene prevista: dipende dal datalogger
   e dalla rete, non dall'inverter, e nella prima versione produceva solo falsi allarmi.

### 4.1 Feature

Le 21 feature di base sono tutte adimensionali o fisiche: storia di r_peer nell'ultima ora, nelle
ultime 2 ore e nelle ultime 24 ore, numero di eventi anomali nelle 24 ore precedenti, istanti dall'ultimo
guasto, scarto rispetto al gemello digitale, irraggiamento e sua variazione, differenza tra temperatura
dei moduli e ambiente, ora del giorno e quota di inverter dell'impianto già in guasto. Le potenze e le
temperature assolute sono escluse, perché legano il modello a un impianto e a un clima specifici.

Nella versione 2 si aggiungono le ricorrenze: per l'istante t si guarda cosa è successo nella stessa
finestra [t, t + 2 h] nei giorni precedenti. Molti fermi dell'impianto 2 si ripetono alla stessa ora
(per esempio un inverter che scatta ogni giorno verso mezzogiorno), e queste feature lo rendono
visibile al modello senza usare informazioni future. I gruppi provati sono:

| Gruppo | Feature |
|---|---|
| ricorrenza_7g | quota dei 7 giorni precedenti con un guasto elettrico nella stessa finestra |
| ricorrenza_impianto | quota di inverter dell'impianto in guasto nella stessa finestra del giorno prima |
| ricorrenza_3g | come ricorrenza_7g sui 3 giorni precedenti, più il minimo di r_peer nella finestra |
| ricorrenza_completa | tutte le precedenti, più guasto nella stessa finestra e nello stesso istante del giorno prima |

### 4.2 Gemello digitale

Stima la potenza normalizzata attesa dati irraggiamento, temperatura dei moduli e ora. I candidati
sono tre: un modello fisico P = a·G·(1 − 0.004·(Tmod − 25)) + b, LightGBM, e il modello fisico con
LightGBM sul residuo.

### 4.3 Classificatori

17 candidati:

- regressione logistica (C = 0.1 e 1);
- random forest (foglia minima 20, 50, 100, più 50 con pesi bilanciati);
- extra trees (foglia minima 10, 20, 50, più 20 e 50 con pesi bilanciati);
- LightGBM (7, 15 o 31 foglie × 50 o 200 campioni minimi per foglia).

Come riferimento senza apprendimento c'è l'euristica "rischio = 1 − r_peer medio dell'ultima ora".

### 4.4 Calibrazione e soglia

I classificatori con pesi bilanciati danno probabilità gonfiate. Nella versione 2 la somma
P(sottoprestazione) + P(fermo) viene ricalibrata con il metodo di Platt (regressione logistica sul logit
del punteggio), stimato sulle predizioni fuori campione delle finestre di validazione. La soglia
d'allarme è quella che massimizza F1 sulle stesse predizioni calibrate. La calibrazione non cambia
l'ordinamento e quindi non cambia l'AUC-PR.

## 5. Protocollo di addestramento, validazione e test

| Periodo | Giorni | Uso |
|---|---|---|
| Finestra 1 | train 15/05–27/05, validazione 28/05–03/06 | scelte del modello |
| Finestra 2 | train 15/05–03/06, validazione 04/06–10/06 | scelte del modello |
| Test | 11/06–17/06 (7 giorni) | valutazione finale |

Lo split è per giorni e mai casuale: con campioni ogni 15 minuti, uno split casuale metterebbe nel test
istanti quasi identici a quelli di training. Le ultime 2 ore di ogni periodo sono escluse, così il
target non sconfina nel periodo successivo.

La prima versione usava una sola finestra di validazione. Con le feature di ricorrenza questo si è
rivelato fragile: un gruppo di feature che migliorava molto la finestra 04/06–10/06 peggiorava quella
precedente. Per questo la scelta ora segue una regola esplicita, applicata in ordine:

1. gemello digitale con nRMSE medio più basso sulle due finestre;
2. gruppo di feature: viene accettato solo se aumenta l'AUC-PR media e non la fa scendere di più di
   0.005 in nessuna finestra (modello di riferimento: extra trees con foglia minima 20);
3. classificatore con AUC-PR media più alta, con le feature scelte;
4. calibrazione e soglia sulle predizioni fuori campione delle due finestre.

Gli scenari valutati sono:

- P1, P2 e P1+P2: scelta sulle finestre di validazione degli stessi impianti, addestramento su train +
  validazione (15/05–10/06), test sugli ultimi 7 giorni. P1+P2 è la configurazione del modello finale.
- P1→P2 e P2→P1: scelta sulle finestre dell'impianto sorgente, addestramento su tutti i suoi 34 giorni,
  test su tutti i 34 giorni dell'altro impianto. Dall'impianto di destinazione si prende solo k
  (sezione 2), che non richiede etichette; soglia e calibrazione restano quelle della sorgente.

Configurazioni scelte:

| Scenario | Gemello | Feature | Classificatore | Soglia |
|---|---|---|---|---:|
| P1 | fisico + LightGBM | ricorrenza_completa | extra trees, foglia 20 | 0.015 |
| P2 | fisico | ricorrenza_impianto | extra trees, foglia 20 | 0.271 |
| P1+P2 | fisico + LightGBM | ricorrenza_7g | extra trees, foglia 20, pesi bilanciati | 0.202 |

Il modello finale usa la configurazione P1+P2 ed è riaddestrato su tutti i dati dei due impianti.

![Gruppi di feature](../results/figures/fig10_gruppi_feature.png)

Sull'impianto 1 la validazione contiene pochissimi istanti positivi (24 e 48 nelle due finestre) e
tutti i modelli hanno AUC-PR intorno a 0.01, con l'euristica davanti. La scelta su questo impianto è
poco più che casuale.

## 6. Metriche

- Insorgenza di guasti elettrici, la metrica principale: AUC-PR (average precision), confrontata con
  la prevalenza. Un classificatore casuale ha AUC-PR uguale alla prevalenza; il rapporto tra le due
  ("lift") rende confrontabili scenari con prevalenze diverse, come i test tra impianti. Si riportano
  anche precision e recall alla soglia scelta in validazione e con un budget fisso del 2 % di istanti
  segnalati.
- Eventi: un evento è l'inizio di un guasto elettrico preceduto da funzionamento normale. È anticipato
  se nelle 2 ore precedenti c'è stato almeno un allarme. Si riportano la quota di eventi anticipati,
  l'anticipo mediano e i falsi allarmi per inverter al giorno (gli allarmi consecutivi contano come uno).
- Stato a 2 ore (4 classi): macro-F1 e MCC, confrontati con la persistenza ("tra 2 ore l'inverter sarà
  nello stato attuale").
- Gemello digitale: nRMSE (RMSE diviso la potenza media misurata) e R².

L'accuratezza non è usata. Con oltre il 90 % di istanti normali, rispondere sempre "normale" darebbe
già un'accuratezza superiore a 0.9.

Gli intervalli di confidenza al 95 % sono calcolati con un bootstrap che ricampiona i giorni interi
(500 ripetizioni). I campioni dello stesso giorno sono correlati e ricampionarli singolarmente darebbe
intervalli troppo stretti.

## 7. Risultati

Le tabelle complete sono in `results/summary.md`.

### 7.1 Insorgenza di guasti elettrici sul test

| Scenario | Prevalenza | AUC-PR [IC95] | Lift | Euristica | Precision / Recall alla soglia |
|---|---:|---|---:|---:|---|
| P1+P2 (modello finale) | 0.029 | 0.185 [0.048–0.360] | 6.4 | 0.084 | 0.17 / 0.55 |
| P2 | 0.057 | 0.245 [0.070–0.445] | 4.3 | 0.105 | 0.24 / 0.37 |
| P1 | 0.004 | 0.155 [0.002–0.275] | 39.4 | 0.063 | 0.08 / 0.38 |
| P1→P2 | 0.109 | 0.208 [0.164–0.254] | 1.9 | 0.178 | 0.24 / 0.17 |
| P2→P1 | 0.004 | 0.034 [0.003–0.089] | 9.8 | 0.014 | 0.06 / 0.07 |

![Curve precision-recall](../results/figures/fig4_curve_precision_recall.png)

### 7.2 Eventi

| Scenario | Eventi | Anticipati | Anticipo mediano | Falsi allarmi / inverter·giorno |
|---|---:|---:|---:|---:|
| P1+P2 (modello finale) | 59 | 42 (71 %) | 90 min | 0.53 |
| P2 | 56 | 37 (66 %) | 45 min | 0.56 |
| P1 | 3 | 2 | 90 min | 0.46 |
| P1→P2 | 403 | 246 (61 %) | 15 min | 0.77 |
| P2→P1 | 15 | 7 (47 %) | 15 min | 0.08 |

Con un budget fisso di allarmi (il 2 % degli istanti a rischio più alto) il modello finale anticipa
23 eventi su 59 con 0.14 falsi allarmi per inverter al giorno. La soglia è quindi una scelta di
esercizio: più eventi anticipati o meno uscite a vuoto.

![Esempio](../results/figures/fig9_esempio_timeline.png)

### 7.3 Stato a 2 ore rispetto alla persistenza

| Scenario | Sistema macro-F1 | Persistenza macro-F1 | Differenza [IC95] |
|---|---:|---:|---|
| P1+P2 | 0.570 | 0.694 | −0.124 [−0.310, −0.072] |
| P2 | 0.668 | 0.698 | −0.030 [−0.294, 0.017] |
| P1 | 0.499 | 0.764 | −0.265 [−0.417, −0.186] |
| P1→P2 | 0.759 | 0.789 | −0.030 [−0.040, −0.021] |
| P2→P1 | 0.559 | 0.600 | −0.041 [−0.139, −0.013] |

Sulla classificazione dello stato a 2 ore il sistema resta peggiore della persistenza. Con la soglia
che massimizza F1 gli allarmi sono molti (842 istanti normali segnalati come fermo nel test P1+P2),
e i guasti, una volta iniziati, durano ore. Il contributo del modello sta nel segnalare in anticipo i
guasti che stanno per iniziare, non nel classificare quelli in corso. Le 22 previsioni di perdita di
comunicazione su istanti poi normali vengono dalla persistenza (inverter senza dati in quel momento),
non dal classificatore.

### 7.4 Gemello digitale

| Scenario | Fisico nRMSE / R² | LightGBM | Fisico + LightGBM |
|---|---|---|---|
| P1 test | 8.5 % / 0.967 | 8.0 % / 0.970 | 7.8 % / 0.972 |
| P2 test | 31.4 % / 0.624 | 31.3 % / 0.626 | 31.3 % / 0.627 |
| P1+P2 test | 20.5 % / 0.835 | 20.9 % / 0.828 | 20.6 % / 0.834 |
| P1→P2 | 25.4 % / 0.763 | 25.1 % / 0.769 | 25.1 % / 0.769 |
| P2→P1 | 11.9 % / 0.936 | 16.3 % / 0.879 | 14.1 % / 0.909 |

Sullo stesso impianto il ML migliora di poco il modello fisico. Passando dall'impianto 2 all'impianto 1,
il modello fisico si trasferisce molto meglio. Sull'impianto 2 l'errore resta alto anche con gli istanti
etichettati normali: con un solo sensore di irraggiamento per 22 inverter, il passaggio delle nuvole
sul campo non è osservabile.

### 7.5 Sensibilità

![Sensibilità](../results/figures/fig8_sensibilita.png)

Cambiando la soglia di sottoprestazione (0.75, 0.80, 0.85) le conclusioni non cambiano. Allungando
l'orizzonte da 1 a 4 ore la prevalenza sale e il lift scende: prevedere più lontano è più difficile.

### 7.6 Confronto con la prima versione

| Scenario | AUC-PR v1 | AUC-PR v2 |
|---|---:|---:|
| P1+P2 | 0.238 | 0.185 |
| P2 | 0.296 | 0.245 |
| P1 | 0.082 | 0.155 |
| P1→P2 | 0.129 | 0.208 |
| P2→P1 | 0.022 | 0.034 |

Sugli eventi del modello finale: v1 36/59 anticipati, anticipo mediano 60 min, 0.43 falsi allarmi per
inverter al giorno; v2 42/59, 90 min, 0.53.

La versione 2 migliora i test tra impianti (P1→P2 ora supera l'euristica, cosa che la v1 non faceva) e
il numero di eventi anticipati, ma perde AUC-PR sul test dello stesso impianto. Il motivo è la regola di
scelta più prudente: le configurazioni della v1 erano state scelte su una sola finestra, proprio quella
che precede il test, e quindi più adattate al periodo finale. Va detto anche che il periodo di test è
lo stesso della prima versione ed è stato guardato durante lo sviluppo della seconda: il confronto tra
versioni è indicativo, non una seconda prova indipendente. Gli intervalli di confidenza delle due
versioni si sovrappongono ampiamente.

## 8. Discussione

- Il modello addestrato su entrambi gli impianti individua l'insorgenza dei guasti circa 6 volte meglio
  del caso e circa 2 volte meglio dell'euristica. Anticipa il 71 % degli eventi con un'ora e mezza di
  anticipo mediano. L'intervallo di confidenza è ampio (AUC-PR tra 0.05 e 0.36), perché nei 7 giorni di
  test ci sono solo 59 eventi.
- Il trasferimento tra impianti dipende soprattutto da quanti guasti ha l'impianto di addestramento.
  Addestrato sull'impianto 1 (quasi sano), il modello ora supera di poco l'euristica sull'impianto 2,
  ma con un lift di appena 1.9. Il caso opposto (P2→P1) mantiene un lift di 10, ma su soli 15 eventi.
- Le feature di ricorrenza aiutano dove i guasti si ripetono (impianto 2), ma non in tutte le finestre:
  per questo vengono accettate con una regola che guarda la finestra peggiore, non solo la media.
- Le probabilità non si trasferiscono tra impianti con prevalenze diverse (fig. 5). La soglia scelta
  su un impianto produce sull'altro troppi o troppo pochi allarmi. Un budget fisso di allarmi è più
  stabile, ma richiede di accettare un certo numero di segnalazioni al giorno.

![Calibrazione](../results/figures/fig5_calibrazione.png)

## 9. Confronto con altri lavori

I risultati in letteratura vanno letti con attenzione: quasi sempre sono ottenuti sullo stesso
impianto, con split casuali e riportando l'accuratezza.

| Lavoro | Dati e compito | Risultato riportato | Differenze rispetto a questo lavoro |
|---|---|---|---|
| Ibrahim et al., Energies 15(3):1082, 2022 | dataset Kaggle "Solar Power Generation Data", un solo inverter dell'impianto 1 (13 anomalie individuate a vista); rilevazione di anomalie con AE-LSTM, Prophet e Isolation Forest | AE-LSTM R² = 98,2 %; Isolation Forest accuratezza 89,6 % (F1 0,945) | stesso dataset, ma un solo inverter e 13 anomalie etichettate a mano: nessuna prova su giorni successivi, altri inverter o l'altro impianto; accuratezza come metrica |
| Kalra et al., Electricity 5(3), 2024 | dataset Kaggle simulato di un impianto residenziale (10.000 campioni); previsione della potenza e rilevazione di guasti | R² = 0,95 | dati simulati; confrontabile con il gemello digitale (R² 0,97 su P1) |
| Notebook pubblici sul dataset | regressione di DC_POWER sull'impianto 1 | R² ≈ 0,99 | split casuale e scala DC non corretta |
| Bommes et al., arXiv:2112.02922, 2022 | immagini IR, addestramento su un impianto e test su un altro | AUROC 73,3–96,6 % su 9 combinazioni di impianti | dati diversi, ma stesso tipo di prova tra impianti: anche lì le prestazioni variano molto con la combinazione |
| Feng et al., SunDown, ACM TCPS 2021 | rilevazione di guasti per pannello confrontando pannelli vicini | 98,8 % su guasti di singolo pannello, 97,2 % su guasti concomitanti | stessa idea del confronto tra pari, ma per rilevare guasti in corso, non per prevederli |

## 10. Il sito

- Analizza dati: si caricano i CSV di un impianto (due file come nel dataset Kaggle, oppure uno solo con
  tutte le colonne). Il sito applica la stessa pulizia, calcola le etichette dello stato attuale e il
  rischio a 2 ore di ogni inverter con il modello finale, e mostra mappa del rischio dell'ultima
  giornata, confronto tra potenza misurata e attesa e azioni consigliate. Servono almeno 3 inverter,
  perché le etichette si basano sul confronto tra pari. Le feature di ricorrenza usano fino a 7 giorni di
  storia: con meno dati il rischio è stimato con meno informazioni e il sito lo segnala.
- Descrivi un problema: dalla descrizione dei sintomi propone le ipotesi di guasto e i controlli da fare.
  Funziona con regole a parole chiave e, se sul server è configurata una chiave API, con un modello
  linguistico che risponde in un formato fisso; se la chiamata fallisce si torna alle regole.
- Esplora, Risultati e Metodo mostrano le predizioni sul test e le tabelle di questa relazione.

## 11. Limiti e prossimi passi

- Le etichette sono ricavate da regole e non da interventi reali di manutenzione. Servirebbe un
  registro degli allarmi o degli interventi per confermarle.
- 34 giorni in una sola stagione e pochi eventi nel test producono intervalli di confidenza ampi.
- Il periodo di test è stato usato anche nella prima versione: per una valutazione davvero nuova
  servirebbero altri giorni o un terzo impianto.
- La soglia d'allarme andrebbe ricalibrata su ogni nuovo impianto, ad esempio con pochi giorni di dati
  etichettati o con un budget di allarmi concordato con chi fa manutenzione.
- Un solo sensore meteo per impianto: ombreggiamenti locali e sporcamento di un singolo inverter non sono
  distinguibili da un guasto.
