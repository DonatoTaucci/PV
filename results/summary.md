# Risultati del modello v2.0

Tabelle prodotte da `scripts/run_experiments.py`.

Validazione in avanti su due finestre (train 2020-05-15→2020-05-27 / val 2020-05-28→2020-06-03, train 2020-05-15→2020-06-03 / val 2020-06-04→2020-06-10); test 2020-06-11→2020-06-17. Orizzonte 120 min, bootstrap 500 ricampionamenti per giorni.

## 1. Selezione

**P1**: gemello `ibrido_fisico+lightgbm`, feature `ricorrenza_completa`, classificatore `extra_trees_leaf20`, soglia 0.0148 (F1 fuori campione 0.0566); insorgenze in validazione [24, 48], prevalenza 0.0057.

| Gemello | nRMSE % (finestre) |
|---|---|
| fisico | [10.17, 10.88] |
| lightgbm | [10.06, 10.79] |
| ibrido_fisico+lightgbm | [9.58, 10.49] |

| Gruppo di feature (extra_trees_leaf20) | AP finestre | AP media | Accettato |
|---|---|---:|---|
| base | [0.0065, 0.0165] | 0.0115 | sì |
| ricorrenza_7g | [0.0069, 0.0144] | 0.0107 | no |
| ricorrenza_impianto | [0.0068, 0.0149] | 0.0108 | no |
| ricorrenza_3g | [0.0062, 0.0114] | 0.0088 | no |
| ricorrenza_completa | [0.0073, 0.0167] | 0.012 | sì |

| Classificatore | AP finestre | AP media |
|---|---|---:|
| euristica_1-r_peer_1h | [0.0071, 0.0219] | 0.0145 |
| extra_trees_leaf20 | [0.0073, 0.0167] | 0.012 |
| extra_trees_leaf50 | [0.0058, 0.0163] | 0.011 |
| random_forest_leaf100 | [0.0059, 0.0149] | 0.0104 |
| random_forest_leaf50 | [0.0061, 0.0138] | 0.01 |
| random_forest_leaf20 | [0.0054, 0.0144] | 0.0099 |
| extra_trees_leaf10 | [0.0056, 0.0141] | 0.0098 |
| extra_trees_leaf50_bil | [0.0069, 0.0092] | 0.0081 |
| extra_trees_leaf20_bil | [0.0071, 0.009] | 0.008 |
| logistica_C0.1 | [0.0029, 0.012] | 0.0074 |
| random_forest_leaf50_bil | [0.0049, 0.0092] | 0.0071 |
| lightgbm_l15_m50 | [0.0032, 0.0095] | 0.0064 |
| lightgbm_l31_m200 | [0.0026, 0.0103] | 0.0064 |
| lightgbm_l31_m50 | [0.0034, 0.0091] | 0.0063 |
| lightgbm_l7_m50 | [0.0027, 0.0097] | 0.0062 |
| logistica_C1 | [0.0037, 0.0082] | 0.006 |
| lightgbm_l15_m200 | [0.0029, 0.0092] | 0.006 |
| lightgbm_l7_m200 | [0.0027, 0.0091] | 0.0059 |

**P2**: gemello `fisico`, feature `ricorrenza_impianto`, classificatore `extra_trees_leaf20`, soglia 0.2712 (F1 fuori campione 0.4361); insorgenze in validazione [562, 661], prevalenza 0.1278.

| Gemello | nRMSE % (finestre) |
|---|---|
| fisico | [29.94, 24.39] |
| lightgbm | [28.7, 28.78] |
| ibrido_fisico+lightgbm | [29.61, 27.01] |

| Gruppo di feature (extra_trees_leaf20) | AP finestre | AP media | Accettato |
|---|---|---:|---|
| base | [0.3008, 0.5786] | 0.4397 | sì |
| ricorrenza_7g | [0.2911, 0.5917] | 0.4414 | no |
| ricorrenza_impianto | [0.3003, 0.5945] | 0.4474 | sì |
| ricorrenza_3g | [0.2646, 0.6021] | 0.4333 | no |
| ricorrenza_completa | [0.2716, 0.62] | 0.4458 | no |

| Classificatore | AP finestre | AP media |
|---|---|---:|
| extra_trees_leaf20 | [0.3003, 0.5945] | 0.4474 |
| extra_trees_leaf10 | [0.3026, 0.5905] | 0.4466 |
| extra_trees_leaf20_bil | [0.2778, 0.6081] | 0.443 |
| extra_trees_leaf50 | [0.2906, 0.5903] | 0.4404 |
| extra_trees_leaf50_bil | [0.2591, 0.6043] | 0.4317 |
| random_forest_leaf20 | [0.2766, 0.5501] | 0.4134 |
| random_forest_leaf50_bil | [0.272, 0.5499] | 0.4109 |
| random_forest_leaf50 | [0.2728, 0.547] | 0.4099 |
| random_forest_leaf100 | [0.2675, 0.5462] | 0.4069 |
| lightgbm_l7_m50 | [0.2758, 0.5317] | 0.4038 |
| lightgbm_l7_m200 | [0.2612, 0.5326] | 0.3969 |
| lightgbm_l15_m50 | [0.2607, 0.5205] | 0.3906 |
| lightgbm_l31_m50 | [0.2559, 0.5205] | 0.3882 |
| lightgbm_l15_m200 | [0.254, 0.5214] | 0.3877 |
| lightgbm_l31_m200 | [0.2493, 0.5079] | 0.3786 |
| logistica_C0.1 | [0.3187, 0.4208] | 0.3698 |
| logistica_C1 | [0.3095, 0.3962] | 0.3528 |
| euristica_1-r_peer_1h | [0.2017, 0.1905] | 0.1961 |

**P1+2**: gemello `ibrido_fisico+lightgbm`, feature `ricorrenza_7g`, classificatore `extra_trees_leaf20_bil`, soglia 0.2022 (F1 fuori campione 0.4504); insorgenze in validazione [586, 709], prevalenza 0.0583.

| Gemello | nRMSE % (finestre) |
|---|---|
| fisico | [20.84, 17.82] |
| lightgbm | [20.61, 18.86] |
| ibrido_fisico+lightgbm | [20.25, 18.0] |

| Gruppo di feature (extra_trees_leaf20) | AP finestre | AP media | Accettato |
|---|---|---:|---|
| base | [0.2753, 0.4982] | 0.3868 | sì |
| ricorrenza_7g | [0.282, 0.5336] | 0.4078 | sì |
| ricorrenza_impianto | [0.2683, 0.5543] | 0.4113 | no |
| ricorrenza_3g | [0.2318, 0.5463] | 0.389 | no |
| ricorrenza_completa | [0.2345, 0.5836] | 0.409 | no |

| Classificatore | AP finestre | AP media |
|---|---|---:|
| extra_trees_leaf20_bil | [0.2551, 0.5732] | 0.4141 |
| extra_trees_leaf20 | [0.282, 0.5336] | 0.4078 |
| extra_trees_leaf10 | [0.2821, 0.5239] | 0.403 |
| extra_trees_leaf50 | [0.2582, 0.5406] | 0.3994 |
| extra_trees_leaf50_bil | [0.2301, 0.5641] | 0.3971 |
| random_forest_leaf50_bil | [0.2584, 0.5252] | 0.3918 |
| random_forest_leaf100 | [0.2602, 0.5126] | 0.3864 |
| random_forest_leaf50 | [0.2668, 0.5021] | 0.3845 |
| random_forest_leaf20 | [0.2717, 0.487] | 0.3793 |
| lightgbm_l7_m50 | [0.2748, 0.481] | 0.3779 |
| lightgbm_l7_m200 | [0.2798, 0.4633] | 0.3715 |
| lightgbm_l15_m50 | [0.273, 0.434] | 0.3535 |
| lightgbm_l15_m200 | [0.2794, 0.4259] | 0.3527 |
| lightgbm_l31_m200 | [0.2806, 0.4145] | 0.3475 |
| logistica_C0.1 | [0.2526, 0.4417] | 0.3472 |
| lightgbm_l31_m50 | [0.2722, 0.4122] | 0.3422 |
| logistica_C1 | [0.2476, 0.4321] | 0.3398 |
| euristica_1-r_peer_1h | [0.1302, 0.1077] | 0.119 |

## 2. Gemello digitale sul test

| Scenario | Modello | nRMSE % | R² | MAE |
|---|---|---:|---:|---:|
| P1_test | fisico | 8.45 | 0.9669 | 0.0235 |
| P1_test | lightgbm | 7.99 | 0.9704 | 0.0207 |
| P1_test | ibrido_fisico+lightgbm | 7.75 | 0.9722 | 0.0198 |
| P2_test | fisico | 31.41 | 0.6242 | 0.0471 |
| P2_test | lightgbm | 31.33 | 0.626 | 0.048 |
| P2_test | ibrido_fisico+lightgbm | 31.28 | 0.6273 | 0.0468 |
| P1+2_test | fisico | 20.49 | 0.8349 | 0.0357 |
| P1+2_test | lightgbm | 20.9 | 0.8284 | 0.0346 |
| P1+2_test | ibrido_fisico+lightgbm | 20.58 | 0.8335 | 0.0336 |
| P1_to_P2 | fisico | 25.42 | 0.7627 | 0.0472 |
| P1_to_P2 | lightgbm | 25.07 | 0.7691 | 0.0433 |
| P1_to_P2 | ibrido_fisico+lightgbm | 25.06 | 0.7693 | 0.0432 |
| P2_to_P1 | fisico | 11.9 | 0.9356 | 0.0387 |
| P2_to_P1 | lightgbm | 16.31 | 0.879 | 0.0454 |
| P2_to_P1 | ibrido_fisico+lightgbm | 14.13 | 0.9092 | 0.0415 |

## 3. Insorgenza di guasti elettrici (metrica primaria: AUC-PR)

| Scenario | Slot positivi | Prevalenza | AP [IC95] | Lift | AP euristica | Soglia val: P / R / F1 | Budget 2%: P / R / F1 |
|---|---:|---:|---|---:|---:|---|---|
| P1 test ultimi 7 gg | 24 | 0.0039 | 0.155 [0.0024–0.2746] | 39.42 | 0.0632 | 0.0789 / 0.375 / 0.1304 | 0.0813 / 0.4167 / 0.1361 |
| P2 test ultimi 7 gg | 311 | 0.0568 | 0.2447 [0.0696–0.4445] | 4.31 | 0.1053 | 0.2397 / 0.373 / 0.2918 | 0.3727 / 0.1318 / 0.1948 |
| P1+2 test ultimi 7 gg | 335 | 0.0289 | 0.1845 [0.0482–0.36] | 6.38 | 0.0844 | 0.168 / 0.5493 / 0.2573 | 0.2371 / 0.1642 / 0.194 |
| P1_to_P2 tra impianti | 2500 | 0.1093 | 0.2075 [0.1639–0.2543] | 1.9 | 0.1784 | 0.2371 / 0.1676 / 0.1964 | 0.4236 / 0.0776 / 0.1312 |
| P2_to_P1 tra impianti | 104 | 0.0035 | 0.0344 [0.0033–0.0887] | 9.81 | 0.0135 | 0.056 / 0.0673 / 0.0611 | 0.0202 / 0.1154 / 0.0344 |

## 4. Eventi (inizio di un guasto elettrico preceduto da stato normale)

| Scenario | Regola | Eventi | Anticipati | Recall evento | Anticipo mediano (min) | Episodi di allarme | Falsi / inverter·giorno |
|---|---|---:|---:|---:|---:|---:|---:|
| P1 test ultimi 7 gg | soglia val | 3 | 2 | 0.6667 | 90.0 | 74 | 0.455 |
| P1 test ultimi 7 gg | budget 2% | 3 | 2 | 0.6667 | 97.5 | 76 | 0.468 |
| P2 test ultimi 7 gg | soglia val | 56 | 37 | 0.6607 | 45.0 | 124 | 0.558 |
| P2 test ultimi 7 gg | budget 2% | 56 | 25 | 0.4464 | 30.0 | 62 | 0.234 |
| P1+2 test ultimi 7 gg | soglia val | 59 | 42 | 0.7119 | 90.0 | 209 | 0.532 |
| P1+2 test ultimi 7 gg | budget 2% | 59 | 23 | 0.3898 | 60.0 | 71 | 0.143 |
| P1_to_P2 tra impianti | soglia val | 403 | 246 | 0.6104 | 15.0 | 820 | 0.765 |
| P1_to_P2 tra impianti | budget 2% | 403 | 152 | 0.3772 | 15.0 | 312 | 0.221 |
| P2_to_P1 tra impianti | soglia val | 15 | 7 | 0.4667 | 15.0 | 66 | 0.08 |
| P2_to_P1 tra impianti | budget 2% | 15 | 9 | 0.6 | 15.0 | 251 | 0.322 |

## 5. Stato a +2 h (4 classi): sistema completo vs persistenza

| Scenario | Sistema macro-F1 / MCC | Persistenza macro-F1 / MCC | Δ macro-F1 [IC95] |
|---|---|---|---|
| P1 test ultimi 7 gg | 0.4993 / 0.448 | 0.7643 / 0.645 | -0.265 [-0.4174–-0.1859] |
| P2 test ultimi 7 gg | 0.6681 / 0.5741 | 0.6984 / 0.668 | -0.0303 [-0.2936–0.017] |
| P1+2 test ultimi 7 gg | 0.5703 / 0.5059 | 0.6938 / 0.6738 | -0.1235 [-0.3099–-0.0718] |
| P1_to_P2 tra impianti | 0.7591 / 0.6206 | 0.7886 / 0.7317 | -0.0295 [-0.0398–-0.0214] |
| P2_to_P1 tra impianti | 0.5588 / 0.5553 | 0.5996 / 0.5911 | -0.0408 [-0.1386–-0.0127] |

## 6. Sensibilità (tra impianti, AP e lift)

| Soglia sottoprestazione | Orizzonte | P1→P2 AP (lift) | P2→P1 AP (lift) |
|---:|---:|---|---|
| 0.75 | 60 min | 0.1775 (3.2) | 0.0995 (73.74) |
| 0.75 | 120 min | 0.2024 (1.87) | 0.0399 (14.81) |
| 0.75 | 240 min | 0.2511 (1.43) | 0.0353 (6.86) |
| 0.8 | 60 min | 0.1802 (3.17) | 0.077 (43.88) |
| 0.8 | 120 min | 0.2075 (1.9) | 0.0344 (9.81) |
| 0.8 | 240 min | 0.2639 (1.49) | 0.0367 (5.42) |
| 0.85 | 60 min | 0.2 (3.43) | 0.0556 (19.6) |
| 0.85 | 120 min | 0.2315 (2.07) | 0.0263 (4.64) |
| 0.85 | 240 min | 0.2875 (1.6) | 0.0368 (3.4) |

## 7. Importanza delle feature (permutazione, calo di AP sul target)

**P1_to_P2**: HOUR_SIN +0.024, R_PEER_MEAN_24H +0.018, R_PEER +0.012, TWIN_RESID +0.010, IRR_DIFF_1H +0.005, R_PEER_MEAN_1H +0.004, EL_AHEAD_7D +0.004, R_PEER_MIN_1H +0.003, TWIN_RESID_MEAN_1H +0.002, R_PEER_MEAN_2H +0.002, R_PEER_TREND_1H +0.002, DELTA_T +0.002
**P2_to_P1**: R_PEER +0.017, TWIN_RESID +0.014, R_PEER_TREND_1H +0.011, R_PEER_MIN_1H +0.009, R_PEER_STD_1H +0.004, PLANT_EL_AHEAD_D1 +0.003, DELTA_T +0.003, TWIN_RESID_MEAN_1H +0.002, PLANT_FRAC_FAULT +0.002, IRRADIATION +0.001, HOUR_COS +0.001, R_PEER_MEAN_1H +0.001

## 8. Modello finale

`ibrido_fisico+lightgbm` + `extra_trees_leaf20_bil` con feature `ricorrenza_7g`, soglia 0.2022, addestrato su entrambi gli impianti.
