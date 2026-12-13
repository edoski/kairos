# KAIROS · Più epoche o più storico?

**Recuperare storia oltre gli ultimi 30 giorni riduce il costo delle decisioni. Allungare il training a 200 epoche non dà un risparmio stabile.** La validazione ha selezionato la **TCN con attività, 18 epoche, training completo** fra 18 configurazioni al seme archiviato. Sul replay storico già esplorato la sua differenza rispetto a KAIROS rolling è **−14.078 wei/gas**, IC 95% **[−92.595, +69.554]**. Il vantaggio economico sul benchmark rimane incerto. [Tabella decisionale](../../outputs/control_exp/epoch_history/decision_table.csv)

| Domanda | Verdetto sulle coorti osservate |
|---|---|
| Più epoche aiutano? | Dipende da rete, seme e periodo. Per la sola MLP, la validazione sceglie 100 epoche e stima −31.744 wei/gas contro 18. Sullo storico il confronto diventa +12.018 [−16.398, +42.690]. Per la TCN di riferimento a 200 epoche il Δ storico è +10.731 [−27.673, +53.702]. |
| Più storia aiuta? | Sì, passando da 30 a 90 giorni su entrambe le coorti, per entrambe le reti e con entrambi i budget. A 10.404 aggiornamenti, sullo storico il training completo risparmia **293.837 wei/gas per la MLP** e **445.530 per la TCN** rispetto ai 30 giorni. L’incremento ulteriore da 90 giorni al training completo ha un effetto più piccolo e sensibile al budget. |
| Il guadagno arriva a Bellman? | Il recupero di storia dai 30 giorni riduce sia l’errore di previsione sia le fee pagate. Allungando il training, invece, l’encoder può migliorare mentre le scelte più costose assorbono il beneficio. La misura per singola origine identifica i passaggi in cui succede. |

**Sensibilità al seme.** In validazione, la TCN a 200 epoche rispetto alla propria baseline a 18 costa +60.989 wei/gas per il seme 2026 e −42.773 per il seme 2027. Sullo storico i due Δ sono +10.731 e +5.121, con entrambi gli IC comprendenti zero. Per la MLP, a 200 epoche il Δ storico è +48.488 per il seme archiviato e −20.946 per il secondo seme, ancora con entrambi gli IC comprendenti zero. La loss di training scende lungo tutte le traiettorie. [Contrasti per seme e lunghezza dei blocchi](../../outputs/control_exp/epoch_history/paired_cost.csv) · [Curve complete](../../outputs/control_exp/epoch_history/loss_by_epoch.csv)

**Quanto passa dalla previsione al costo.** A 10.404 aggiornamenti, sul replay storico passare da 30 giorni al training completo riduce l’RMSE della legge del kernel di 0,003007 per la MLP e di 0,003851 per la TCN. Nello stesso confronto la CRPS media diminuisce di 0,002124 e 0,002736. Tutti e quattro gli IC appaiati escludono zero, come quelli sui costi. [Score per orizzonte e differenze appaiate](../../outputs/control_exp/epoch_history/paired_forecast.csv)

**Dove termina il vantaggio della storia.** A parità di 10.404 aggiornamenti, per la TCN lo storico completo rispetto a 90 giorni dà +1.521 wei/gas [−36.291, +40.099] sul replay. A 18 epoche dà −38.188 [−73.361, −2.627] sullo stesso periodo. Il primo confronto tiene fisso il numero di passi, il secondo espone la rete a più passi con più dati. Le finestre più brevi cambiano anche la rappresentatività dei regimi di prezzo e la numerosità delle transizioni del kernel. Questi risultati riguardano il recupero del periodo già disponibile nella copia locale e il seme comune 2026. [Confronti diretti fra tutte le finestre](../../outputs/control_exp/epoch_history/history_contrasts.csv)

## Protocollo e riproduzione della baseline

La domanda economica è quanto costa, in wei/gas, scegliere uno dei cinque blocchi successivi al parent appena chiuso. L’header di quel parent determina già la base fee intera della prima opportunità. Dopo ogni attesa si osserva il nuovo parent. Il costo è la fee intera del blocco scelto. Il regret sottrae il minimo dei cinque prezzi e l’accuracy richiede la prima occorrenza di quel minimo. Con inclusione certa, priority fee zero e invio obbligatorio all’ultima opportunità, il Bellman di Alessio confronta il prezzo noto con il valore atteso dell’attesa. Invia in parità. KAIROS applica in cascata le quattro teste Ethereum pubblicate, da cinque a due opportunità, con la stessa deadline. [Matematica di Alessio](math_correction.md) · [Protocollo di conferma originale](protocollo_conferma_timing.md)

È un esperimento retrospettivo sul Corpus Ethereum pubblicato, UUID `e7b17cfb-320d-4e6c-93c1-06dbc24f312d`. Il manifest attesta 1.654.536 header, dal 3 dicembre 2025 al 22 luglio 2026. Le 400 righe precedenti il training fanno parte del margine iniziale del paper. I parent sono consecutivi e separati da 200 origini escluse fra ruoli. Ogni input usa i blocchi chiusi da h−19 a h, ogni etichetta di fullness usa h+1…h+4 e ogni costo realizzato è la base fee di uno dei blocchi h+1…h+5. Date in UTC. [Manifest del Corpus](../../outputs/zenodo-22094893/datasets/e7b17cfb-320d-4e6c-93c1-06dbc24f312d/manifest.json) · [Coorti congelate](../../outputs/control_exp/predictive_error/cohort.csv)

| Ruolo | Primo e ultimo parent, inclusi | Origini | Periodo |
|---|---|---:|---|
| Training completo | 23.936.094–25.118.158 | 1.182.065 | 3 dicembre 2025–17 maggio 2026 |
| Validazione cronologica | 25.118.359–25.268.763 | 150.405 | 18 maggio–7 giugno 2026 |
| Replay storico già esplorato | 25.268.964–25.590.029 | 321.066 | 8 giugno–22 luglio 2026 |

L’inventario locale dei Corpus canonici contiene un solo storico Ethereum. Gli altri due UUID Zenodo sono Polygon e Avalanche. Le copie Ethereum derivate per gli esperimenti di luglio e la fixture sintetica non estendono la copertura. Il test misura quindi il recupero di storia disponibile avvicinandosi al training completo. [Identità delle tre chain](../../experiments/feature_ablation.py) · [Inventario dell’archivio Zenodo](../../experiments/math_exp/stats_analysis/README.md)

Il checkpoint MLP di riferimento è `distributional_bellman/fit_64.pkl` con il kernel `distributional_refinement/winner.pkl`. Il riferimento TCN è `predictive_error/validation/activity.pt`. Entrambe le reti classificano 64 prototipi di quattro fullness future, con fullness pari a 2 gasUsed/gasLimit. La MLP usa 74 feature statiche e due strati nascosti da 96 e 64 unità con ReLU. La TCN aggiunge, sulle stesse 20 osservazioni, i profili ordinati di fullness, log(1+tx count) e log(1+tip P50/P90). Usa cinque gruppi di quattro blocchi, 23 canali e dilatazioni 1, 2, 4. Entrambe hanno 64 logit e quattro uscite ausiliarie. [Feature ordinate, fit e impronte congelate](manifest_conferma_timing.json)

La loss è cross-entropy del cluster più 0,25 volte l’MSE delle quattro uscite ausiliarie trasformate con 2·sigmoid. La standardizzazione usa il training e tronca a ±8 deviazioni. AdamW mantiene learning rate 0,001, weight decay 0,0001 e batch 2.048 anche dopo l’epoca 18. Ciascuna coppia finestra–rete ha una sola traiettoria per seme. Ogni epoca salva pesi, stato di AdamW, generatore dello shuffle e RNG di Torch. Il fit completo usa i prototipi e i donatori autenticati del congelamento. Le finestre corte ammettono i parent in (ultimo parent − 30 o 90 giorni, ultimo parent], con 19 header precedenti per il solo contesto iniziale. Ogni finestra corta riapprende i 64 prototipi con MiniBatchKMeans sul proprio training, seme 2026, stride 3, batch 4.096, tre inizializzazioni e massimo 100 iterazioni. Tutti i suoi parent contribuiscono alle etichette e alle medie dei donatori. [Codice di training](../../experiments/math_exp/control_exp/epoch_history/train.py) · [Preparazione delle finestre](../../experiments/math_exp/control_exp/epoch_history/data.py)

Per ogni checkpoint, le probabilità dei prototipi pesano le medie dei rispettivi donatori. La previsione della prima fullness e la media delle tre seguenti determinano la cella del kernel. Ogni quartile del prezzo iniziale ha 64 fasce del primo segnale e quattro fasce condizionali del secondo. Soglie, header rappresentativi delle 32 classi di fullness e probabilità congiunte di marca e prossimo stato vengono ristimati sul solo training di quel checkpoint. Il quartile iniziale resta fisso nel singolo episodio. Il replay usa il medesimo kernel salvato durante la validazione. [Ricetta del kernel](../../experiments/math_exp/control_exp/distributional_bellman/research_kernel.py)

La scelta minimizza la somma delle fee intere in validazione sul seme comune 2026. Il seme 2027 misura la sensibilità sullo storico completo. Gli IC al 95% ricampionano congiuntamente le origini in blocchi circolari di tre giorni UTC, con 5.000 repliche e seed 2026. Ogni replica divide la somma delle differenze per il numero di origini estratte. Sono IC puntuali a pesi fissati, senza correzione per selezione o molteplicità. Il replay storico si apre per i nuovi checkpoint dopo il lock di validazione. Le finestre agosto–novembre 2026 e 1 gennaio–14 febbraio 2027 restano riservate. [Piano di analisi](../../experiments/math_exp/control_exp/epoch_history/protocol.json) · [Lock di selezione](../../outputs/control_exp/epoch_history/selection.json)

<!-- tables -->

## Risultati per checkpoint

Ogni Δ è candidato meno riferimento, in wei/gas. Un valore negativo indica un risparmio. Costo e regret assoluti nella prima tabella sono in milioni di wei/gas (Mwei/gas).

| Configurazione selezionata | Coorte | Costo | Regret | Primo minimo | Δ contro KAIROS [IC 95%] |
|---|---|---:|---:|---:|---:|
| TCN con attività, full, 18,00 ep. | Validazione | 271,617630 | 7,982227 | 44,194% | −87.446 [−234.402, +23.042] |
| TCN con attività, full, 18,00 ep. | Storico | 175,816681 | 5,533660 | 43,828% | −14.078 [−92.595, +69.554] |

### Più epoche sugli stessi dati

Seme di riferimento 2026. La loss è la media pesata dei minibatch dell’epoca. CRPS e RMSE qui riassumono le quattro fullness future della legge del kernel in validazione. L’RMSE aggregato è la radice della media dei quattro MSE. Gli IC confrontano gli stessi parent con il checkpoint a 18 della propria rete.

| Rete | Ep. | Loss | CRPS | RMSE | Δ vs 18 validazione [IC 95%] | Δ vs 18 storico [IC 95%] |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 18 | 3,83741 | 0,22276 | 0,39990 | +0 [+0, +0] | +0 [+0, +0] |
| MLP | 30 | 3,83178 | 0,22274 | 0,39983 | +24.369 [−14.890, +59.440] | +38.228 [−665, +77.851] |
| MLP | 50 | 3,82743 | 0,22273 | 0,39983 | −7.845 [−63.234, +36.269] | +67.527 [+15.684, +131.831] |
| MLP | 100 | 3,82344 | 0,22270 | 0,39983 | −31.744 [−97.277, +17.178] | +12.018 [−16.398, +42.690] |
| MLP | 200 | 3,82006 | 0,22277 | 0,39995 | −12.078 [−63.699, +34.681] | +48.488 [−9.149, +115.404] |
| TCN con attività | 18 | 3,82787 | 0,22252 | 0,39962 | +0 [+0, +0] | +0 [+0, +0] |
| TCN con attività | 30 | 3,82156 | 0,22255 | 0,39957 | +60.773 [+14.063, +133.968] | +32.892 [+4.262, +62.291] |
| TCN con attività | 50 | 3,81678 | 0,22254 | 0,39955 | +16.524 [−37.533, +75.345] | +5.778 [−22.214, +32.122] |
| TCN con attività | 100 | 3,81181 | 0,22247 | 0,39952 | +34.813 [−28.388, +130.349] | −33.277 [−70.374, +6.595] |
| TCN con attività | 200 | 3,80782 | 0,22256 | 0,39964 | +60.989 [−899, +148.049] | +10.731 [−27.673, +53.702] |

![Loss per epoca, CRPS e costo di validazione](../../outputs/control_exp/epoch_history/curve_epoche.png)

### Quantità di storico

Tutte le finestre terminano al medesimo parent. A 18 epoche, 30 giorni (215.334 parent) comportano 1.908 aggiornamenti, 90 giorni (645.532 parent) ne comportano 5.688 e il training completo ne comporta 10.404. Il budget alternativo ferma le finestre corte esattamente all’aggiornamento 10.404, anche a epoca parziale. Le ultime righe della loro curva distinguono la loss della frazione di epoca. Il confronto include l’effetto congiunto di un diverso periodo di osservazione e della ristima di codebook, normalizzazione e kernel.

| Rete | Budget | Storico completo meno | Δ validazione [IC 95%] | Δ storico [IC 95%] |
|---|---|---|---:|---:|
| MLP | 18 epoche | 30 giorni | −221.429 [−451.596, −81.658] | −332.431 [−410.608, −266.235] |
| MLP | 18 epoche | 90 giorni | −42.795 [−254.344, +101.826] | −34.037 [−76.681, +5.238] |
| MLP | 10.404 passi | 30 giorni | −266.901 [−479.273, −127.921] | −293.837 [−375.727, −225.372] |
| MLP | 10.404 passi | 90 giorni | −34.948 [−228.369, +107.061] | −23.901 [−57.888, +8.355] |
| TCN con attività | 18 epoche | 30 giorni | −254.702 [−642.352, −8.898] | −321.306 [−401.990, −243.530] |
| TCN con attività | 18 epoche | 90 giorni | −98.525 [−374.766, +74.710] | −38.188 [−73.361, −2.627] |
| TCN con attività | 10.404 passi | 30 giorni | −443.634 [−892.704, −148.761] | −445.530 [−550.080, −357.040] |
| TCN con attività | 10.404 passi | 90 giorni | −83.681 [−334.729, +85.951] | +1.521 [−36.291, +40.099] |

![Differenza fra finestre brevi e intera](../../outputs/control_exp/epoch_history/finestre.png)

### Dalla previsione alla decisione

Passaggio da 18 a 200 epoche, seme 2026, storico completo. La cella è la coppia di ranghi dei quantili nel quartile di prezzo iniziale. Le soglie vengono riapprese a ciascun checkpoint. Il margine relativo è (valore atteso dell’attesa − prezzo noto) / prezzo noto. La tabella usa il valore assoluto della sua variazione alla prima opportunità, in punti percentuali. Un cambio di blocco comprende anche divergenze dopo una prima attesa condivisa.

| Rete | Coorte | Cella cambiata | Δ assoluto medio del margine (pp) | Prima azione cambiata | Blocco cambiato | Meno caro / più caro |
|---|---|---:|---:|---:|---:|---:|
| MLP | Validazione | 141.814 | 0,670 | 7.818 | 22.976 | 11.491 / 11.485 |
| TCN con attività | Validazione | 141.945 | 0,684 | 7.786 | 23.410 | 11.514 / 11.896 |
| MLP | Storico | 302.109 | 0,735 | 18.458 | 50.125 | 25.093 / 25.032 |
| TCN con attività | Storico | 301.632 | 0,738 | 18.681 | 51.068 | 25.587 / 25.481 |

### Verifica della baseline e delle risorse

- Validazione. Per entrambi i Bellman a 18 epoche coincidono tutte le celle iniziali e tutti gli offset sulle 150.405 origini. Anche tutte le decisioni della cascata KAIROS ricalcolata dalle quattro teste native coincidono. Le verifiche appaiano altezza, timestamp e cinque fee intere.
- Storico. Per entrambi i Bellman a 18 epoche coincidono tutte le celle iniziali e tutti gli offset sulle 321.066 origini. Anche tutte le decisioni della cascata KAIROS ricalcolata dalle quattro teste native coincidono. Le verifiche appaiano altezza, timestamp e cinque fee intere.

Il controllo indipendente su 168 coppie origine–checkpoint ricalcola i segnali dai soli 20 header visibili a ciascuna delle quattro decisioni possibili prima della deadline. Gli offset e le fee scelte coincidono. Scarto massimo dei segnali 3.11e-07, del margine relativo 4.99e-15. [Controlli sui prefissi in validazione](../../outputs/control_exp/epoch_history/verification_validation.json) · [Controlli sui prefissi storici](../../outputs/control_exp/epoch_history/verification_testing.json)

CPU con due thread Torch per fit, PyTorch 2.7.1. CUDA e MPS risultavano indisponibili nel processo di esecuzione. Tempi trascorsi di addestramento sullo storico completo con processi concorrenti, esclusa la preparazione. Il picco RSS è per processo.

| Rete | Seme | Epoche | Aggiornamenti | Minuti | Picco RSS (GB decimali) |
|---|---:|---:|---:|---:|---:|
| TCN con attività | 2026 | 200 | 115.600 | 17,0 | 1,42 |
| TCN con attività | 2027 | 200 | 115.600 | 14,7 | 1,24 |
| MLP | 2026 | 200 | 115.600 | 7,7 | 1,02 |
| MLP | 2027 | 200 | 115.600 | 5,6 | 0,89 |

<!-- end tables -->

## Un caso in cui la previsione migliora e il costo sale

Sul training completo, passando da 18 a 30 epoche, la TCN con attività (seme 2026) riduce l’RMSE aggregato della previsione dei donatori da 0,399264 a 0,399044 in validazione. Il Δ è −0,000220 [−0,000308, −0,000137]. Dopo la proiezione sui due segnali e la propagazione nel kernel, il Δ RMSE si riduce a −0,000055 [−0,000143, +0,000023] e il Δ CRPS è +0,000025 [−0,000059, +0,000100]. Il costo **sale di 60.773 wei/gas** [+14.063, +133.968]. [Previsioni appaiate](../../outputs/control_exp/epoch_history/paired_forecast.csv) · [Confronti economici](../../outputs/control_exp/epoch_history/paired_cost.csv)

Su 150.405 origini, 134.360 cambiano cella iniziale (89,33%). Il margine stop/attesa alla radice si sposta in media di 0,455 punti percentuali in valore assoluto. Cambiano la prima azione 5.344 origini e il blocco finale 17.431. Tra queste ultime, 8.230 risparmiano in media 13,39 milioni di wei/gas e 9.201 pagano in media 12,97 milioni in più. Il quartile iniziale di prezzo più alto contribuisce da solo +51.000 dei +60.773 wei/gas medi. Nei 3.868 parent entro lo 0,2% dalla parità iniziale del riferimento, il contributo è −11.865 wei/gas sul totale. Gli altri parent contribuiscono +72.637. Le piccole differenze nelle somme stampate sono arrotondamenti. [Diagnostica per prezzo, cella e margine](../../outputs/control_exp/epoch_history/full/activity/s2026/e030_validation/diagnostics.csv)

Sul replay storico, per la stessa TCN a 200 epoche contro 18 cambiano 301.632 celle iniziali, 18.681 prime azioni e 51.068 blocchi finali. Alla prima decisione divergente, i casi entro lo 0,2% dalla parità secondo la baseline contribuiscono −19.794 wei/gas alla media generale. I casi più lontani contribuiscono +30.525. Il saldo è +10.731. Con la MLP a 200 epoche il solo quartile di prezzo più alto contribuisce +45.845 dei +48.488 wei/gas di costo aggiuntivo. [Diagnostica storica](../../outputs/control_exp/epoch_history/diagnostics.csv)

**Uso di una previsione identica.** I due kernel MLP già congelati consentono un controllo distinto a pesi e donatori identici. Portando la prima partizione da 32 a 64 fasce, con quattro fasce del secondo segnale, il Δ è −5.540 wei/gas [−19.666, +8.188] in validazione. Sullo storico cambiano blocco 8.131 origini e il Δ è −205 [−10.128, +8.365]. Questa particolare risoluzione più fine ha un effetto economico incerto. L’esperimento non identifica quanta parte dell’errore residuo sia recuperabile. [Controllo di validazione](../../outputs/control_exp/epoch_history/audit_validation.json) · [Controllo storico](../../outputs/control_exp/epoch_history/audit_testing.json)

## Artefatti e riproduzione

- [Tabella decisionale per checkpoint e ruolo](../../outputs/control_exp/epoch_history/decision_table.csv) · [CRPS, RMSE del kernel e RMSE dell’encoder per orizzonte](../../outputs/control_exp/epoch_history/forecast.csv)
- [Differenze appaiate di costo](../../outputs/control_exp/epoch_history/paired_cost.csv) · [Differenze appaiate di previsione](../../outputs/control_exp/epoch_history/paired_forecast.csv) · [Confronti diretti fra finestre](../../outputs/control_exp/epoch_history/history_contrasts.csv)
- [Celle, margini, cambi di azione e contributi in wei](../../outputs/control_exp/epoch_history/diagnostics.csv) · [Loss, tempi e memoria per epoca](../../outputs/control_exp/epoch_history/loss_by_epoch.csv) · [Risorse per traiettoria](../../outputs/control_exp/epoch_history/resources.csv)
- [Manifest e impronte](../../outputs/control_exp/epoch_history/manifest.json) · [Codice di valutazione](../../experiments/math_exp/control_exp/epoch_history/evaluate.py) · [Riduzione e verifiche aritmetiche](../../experiments/math_exp/control_exp/epoch_history/results.py)

Dalla radice del branch `math-dev`, con il Corpus, gli asset KAIROS, la `.venv` locale e l’interprete di ricerca con scikit-learn 1.7.1 già disponibili, il comando seguente prepara i dati, allena o riprende le traiettorie e ricalcola le tabelle. L’output di ogni checkpoint contiene il modello riprendibile, il kernel compresso, i dati giornalieri e il Parquet per origine con altezze, timestamp, cinque fee, offset e margini.

```bash
bash experiments/math_exp/control_exp/epoch_history/run.sh
```
