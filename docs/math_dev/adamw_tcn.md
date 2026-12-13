# KAIROS · AdamW fisso o adattivo per la TCN con attività?

**Mantengo il riferimento a 18 epoche.** Lo scheduler ha ridotto il learning rate sette volte per seme. Sul replay storico a 100 epoche, con lo stesso numero di aggiornamenti, l’adattivo costa **22.089 wei/gas in più** nel confronto primario e **28.543 in meno** nel controllo di sensibilità. Il segno cambia con il seme. Entrambi gli intervalli economici includono zero. Il risultato non dimostra né un risparmio stabile né equivalenza fra i piani.

La validazione economica del seme 2026 sceglie in entrambi i casi lo stesso checkpoint iniziale. Il vantaggio storico di quel checkpoint su KAIROS rolling resta incerto, **−14.078 wei/gas** con IC 95% [−92.595, +69.554]. Tutte le misure di giugno–luglio sono una verifica retrospettiva su dati già esplorati.

[Checkpoint](../../outputs/control_exp/lr_schedule/checkpoints.csv) · [Contrasti con IC](../../outputs/control_exp/lr_schedule/contrasts.csv) · [Curve per epoca](../../outputs/control_exp/lr_schedule/curves.csv) · [Diagnostica](../../outputs/control_exp/lr_schedule/diagnostics.csv) · [Giorni a 100 epoche](../../outputs/control_exp/lr_schedule/daily_100.csv)

## 1. Stesso budget, epoca 100

Ogni Δ è **adattivo meno fisso**. Un segno negativo favorisce l’adattivo per CRPS, costo e regret. Per l’accuracy è favorevole un segno positivo. Le parentesi riportano IC al 95% da blocchi di tre giorni. La scala del CRPS è in milionesimi, quindi +155,9 equivale a +0,0001559. I punti percentuali sono indicati con pp.

| Periodo | Seme | Δ CRPS encoder × 10⁶ | Δ CRPS kernel × 10⁶ | Δ costo e regret, wei/gas | Δ accuracy, pp |
|---|---:|---:|---:|---:|---:|
| Selezione | 2026 | +89,4 [−38,4 … +221,2] | +16,6 [−66,6 … +99,0] | −32.032 [−125.689 … +47.312] | −0,013 [−0,121 … +0,107] |
| Selezione | 2027 | −121,3 [−170,5 … −65,1] | −79,3 [−121,1 … −42,8] | −83.838 [−159.201 … −13.858] | +0,132 [−0,098 … +0,356] |
| Replay | 2026 | +155,9 [+49,5 … +270,3] | +140,3 [+20,1 … +272,7] | +22.089 [−21.008 … +61.957] | −0,084 [−0,267 … +0,112] |
| Replay | 2027 | −243,7 [−290,6 … −200,2] | −140,7 [−191,0 … −92,6] | −28.543 [−61.754 … +1.336] | +0,141 [+0,042 … +0,252] |

**Previsione.** Sul replay con il seme 2026 peggiorano sia la distribuzione dell’encoder sia quella del kernel. Con il seme 2027 migliorano entrambe. I quattro IC sulle differenze di CRPS nel replay escludono zero, in direzioni opposte tra i semi. La compressione nel kernel conserva il segno e attenua la differenza, soprattutto nel secondo seme.

**Costo.** Sul seme principale il risparmio osservato in selezione si inverte nel replay. L’aggravio medio storico vale lo 0,0126% del costo fisso. Con il seme 2027 il risparmio vale lo 0,0162% e l’accuracy aumenta di 0,141 pp, ma il limite superiore dell’IC di costo arriva a +1.336 wei/gas. L’adattivo costa meno in 17 giorni su 45 per il 2026 e in 32 per il 2027. I giorni hanno pesi diversi nel costo complessivo.

**Riferimento a 18 epoche.** Sul replay 2026 l’adattivo a 100 risparmia 11.188 wei/gas rispetto a 18, con IC [−37.114, +14.607]. Il fisso a 100 risparmia 33.277 [−70.374, +6.595]. Il confronto fra i due piani isola così un aggravio di 22.089 per l’adattivo. Scegliere il fisso a 100 solo perché qui ha il costo osservato più basso riutilizzerebbe il replay per la selezione.

![Differenze appaiate di CRPS e costo per seme ed epoca](../../outputs/control_exp/lr_schedule/costo_bellman.png)

## 2. Quando è intervenuto lo scheduler

Il valore iniziale è 0,001. La riduzione scatta dopo cinque epoche senza un miglioramento assoluto di almeno 0,00001. Il nuovo tasso si applica al primo aggiornamento dell’epoca successiva. L’ultimo passaggio da 0,000015625 si ferma al minimo consentito di 0,00001.

| Seme | Riduzioni a fine epoca | Prima epoca a 0,00001 | CRPS guida a 100, fisso | CRPS guida a 100, adattivo |
|---|---|---:|---:|---:|
| 2026 | 24, 39, 44, 49, 54, 59, 64 | 65 | 0,2197279 | 0,2198724 |
| 2027 | 25, 32, 37, 42, 47, 52, 57 | 58 | 0,2200748 | 0,2198098 |

![Learning rate effettivo e CRPS prima del kernel](../../outputs/control_exp/lr_schedule/learning_rate_crps.png)

## 3. Checkpoint scelti prima del replay

La regola minimizza la somma delle fee intere sulle 100.167 origini di selezione, separatamente per piano e seme. In caso di parità vince l’epoca più bassa. I confronti selezionati possono avere budget differenti. Costo e differenze sono in wei/gas. Le cifre sono arrotondate dopo aver calcolato gli scarti.

| Periodo | Seme | Piano | Epoca | Costo | Δ vs 18 stesso seme | Δ vs rolling |
|---|---:|---:|---:|---:|---:|---:|
| Selezione | 2026 | Fisso | 18 | 333.313.798 | 0 [0, 0] | −116.236 [−322.159, +41.691] |
| Selezione | 2026 | Adattivo | 18 | 333.313.798 | 0 [0, 0] | −116.236 [−322.159, +41.691] |
| Selezione | 2027 | Fisso | 50 | 333.372.356 | −136.429 [−231.757, −52.615] | −57.678 [−182.969, +73.477] |
| Selezione | 2027 | Adattivo | 100 | 333.359.455 | −149.331 [−242.205, −67.499] | −70.579 [−197.647, +68.328] |
| Replay | 2026 | Fisso | 18 | 175.816.681 | 0 [0, 0] | −14.078 [−92.595, +69.554] |
| Replay | 2026 | Adattivo | 18 | 175.816.681 | 0 [0, 0] | −14.078 [−92.595, +69.554] |
| Replay | 2027 | Fisso | 50 | 175.813.079 | −30.637 [−61.048, +1.013] | −17.680 [−91.437, +63.162] |
| Replay | 2027 | Adattivo | 100 | 175.803.953 | −39.762 [−57.869, −21.277] | −26.805 [−102.626, +49.925] |

Nel 2026 il confronto selezionato ha Δ zero per costruzione. Per il 2027, l’adattivo a 100 contro il fisso a 50 dà **−9.125** [−40.187, +18.525] sul replay. Contro la **TCN originale del 2026 a 18**, il fisso selezionato del 2027 dà −3.603 [−38.063, +33.227] e l’adattivo −12.728 [−36.731, +13.019]. Il vantaggio più ampio di −39.762 nella tabella usa la diversa baseline del 2027. Trasferendo al 2027 le epoche scelte dal seme principale si confronta di nuovo il checkpoint comune a 18 e il Δ è zero.

## 4. Dove cambiano le decisioni

La cella iniziale è la coppia dei ranghi dei due segnali nel quartile di prezzo di partenza. Ogni kernel ha soglie proprie, quindi una stessa cella ordinale può avere una legge diversa. Il margine è il costo atteso dell’attesa meno il prezzo noto, diviso per quel prezzo. Un margine positivo favorisce l’invio. Lo spostamento è la variazione assoluta media del margine alla prima opportunità.

| Periodo | Seme | Cella diversa | Spostamento, pp | Prima azione diversa | Blocco diverso | Risparmio / aggravio | Contributo Q4 | Contributo 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Selezione | 2026 | 91.263 | 0,519 | 3.985 | 11.801 | 5.871 / 5.930 | −32.615 | −26.106 |
| Selezione | 2027 | 91.198 | 0,510 | 3.844 | 11.972 | 6.033 / 5.939 | −77.396 | −51.612 |
| Replay | 2026 | 291.972 | 0,550 | 13.500 | 37.639 | 18.316 / 19.323 | +5.878 | +2.072 |
| Replay | 2027 | 290.658 | 0,528 | 12.366 | 36.727 | 18.654 / 18.073 | −7.786 | −8.596 |

La tabella confronta l’epoca 100. I contributi dividono il saldo del gruppo per **tutte** le origini, in wei/gas. Q4 usa il quartile di prezzo più alto definito sul training. L’1% individua a posteriori le maggiori differenze assolute di costo, incluse quelle favorevoli. Questi due gruppi possono sovrapporsi.

**Il costo aggiuntivo del 2026 si forma dopo la prima attesa.** Sul replay le 13.500 prime azioni diverse contribuiscono −256 wei/gas. Le 24.139 divergenze successive contribuiscono +22.345. Considerando invece il margine del fisso al primo disaccordo, i casi entro lo 0,2% dalla parità contribuiscono −17.343 e gli altri +39.432. La fascia di prezzo Q3 contribuisce +20.524. Le decisioni più estreme spiegano solo +2.072 dei +22.089 complessivi.

**Un caso di previsione migliore e costo peggiore.** In selezione a 50 epoche, seme 2026, i CRPS di encoder e kernel scendono rispettivamente di circa 0,000016 e 0,000011. Il costo cresce di 6.973 wei/gas [−41.845, +49.934]. Gli IC di tutte e tre le differenze includono zero. Cambiano 85.318 celle iniziali, il margine si sposta in media di 0,358 pp, cambiano 2.686 prime azioni e 8.686 blocchi finali. Nelle 1.002 origini con maggiore differenza assoluta di costo peggiorano entrambi i CRPS. Il loro contributo di +28.159 supera il risparmio di 21.186 delle altre origini. È una scomposizione descrittiva, senza una regola per riconoscere quei casi in anticipo.

## 5. Tutti i checkpoint

Costo e regret medi in wei/gas. L’accuracy misura la quota di origini in cui si sceglie il primo minimo. La riga comune a 18 vale per entrambi i piani dello stesso seme. Nei CSV `selection` indica il secondo sottoperiodo di validazione e `replay` la verifica retrospettiva. In `contrasts.csv` il filtro `test = same_epoch` confronta i piani alla medesima epoca e `test = selected` confronta i due vincitori della selezione.

### Selezione

| Seme | Piano | Epoca | CRPS encoder | CRPS kernel | Costo | Regret | Primo minimo |
|---|---:|---:|---:|---:|---:|---:|---:|
| — | Rolling | — | — | — | 333.430.034 | 9.880.947 | 42,613% |
| 2026 | Comune | 18 | 0,2222754 | 0,2231427 | 333.313.798 | 9.764.710 | 44,171% |
| 2026 | Fisso | 30 | 0,2221247 | 0,2231399 | 333.389.327 | 9.840.240 | 43,658% |
| 2026 | Adattivo | 30 | 0,2221731 | 0,2231627 | 333.329.673 | 9.780.585 | 43,722% |
| 2026 | Fisso | 50 | 0,2220859 | 0,2231198 | 333.330.774 | 9.781.687 | 43,893% |
| 2026 | Adattivo | 50 | 0,2220703 | 0,2231085 | 333.337.747 | 9.788.660 | 43,840% |
| 2026 | Fisso | 100 | 0,2219911 | 0,2231037 | 333.369.839 | 9.820.751 | 43,865% |
| 2026 | Adattivo | 100 | 0,2220805 | 0,2231202 | 333.337.807 | 9.788.720 | 43,852% |
| 2027 | Comune | 18 | 0,2222573 | 0,2231511 | 333.508.785 | 9.959.698 | 43,580% |
| 2027 | Fisso | 30 | 0,2221024 | 0,2231725 | 333.450.733 | 9.901.646 | 43,646% |
| 2027 | Adattivo | 30 | 0,2220894 | 0,2231176 | 333.414.404 | 9.865.317 | 43,835% |
| 2027 | Fisso | 50 | 0,2220981 | 0,2231230 | 333.372.356 | 9.823.269 | 43,918% |
| 2027 | Adattivo | 50 | 0,2220921 | 0,2231161 | 333.361.516 | 9.812.428 | 43,877% |
| 2027 | Fisso | 100 | 0,2222164 | 0,2231968 | 333.443.293 | 9.894.206 | 43,727% |
| 2027 | Adattivo | 100 | 0,2220951 | 0,2231174 | 333.359.455 | 9.810.368 | 43,859% |

### Replay

| Seme | Piano | Epoca | CRPS encoder | CRPS kernel | Costo | Regret | Primo minimo |
|---|---:|---:|---:|---:|---:|---:|---:|
| — | Rolling | — | — | — | 175.830.759 | 5.547.737 | 42,471% |
| 2026 | Comune | 18 | 0,2318848 | 0,2332872 | 175.816.681 | 5.533.660 | 43,828% |
| 2026 | Fisso | 30 | 0,2318392 | 0,2334202 | 175.849.574 | 5.566.552 | 43,565% |
| 2026 | Adattivo | 30 | 0,2318587 | 0,2334077 | 175.845.448 | 5.562.426 | 43,662% |
| 2026 | Fisso | 50 | 0,2318752 | 0,2334490 | 175.822.460 | 5.539.438 | 43,810% |
| 2026 | Adattivo | 50 | 0,2317249 | 0,2333013 | 175.811.228 | 5.528.207 | 43,883% |
| 2026 | Fisso | 100 | 0,2315713 | 0,2331576 | 175.783.404 | 5.500.382 | 43,974% |
| 2026 | Adattivo | 100 | 0,2317272 | 0,2332979 | 175.805.493 | 5.522.471 | 43,890% |
| 2027 | Comune | 18 | 0,2318181 | 0,2332573 | 175.843.716 | 5.560.694 | 43,869% |
| 2027 | Fisso | 30 | 0,2317835 | 0,2333263 | 175.854.858 | 5.571.837 | 43,839% |
| 2027 | Adattivo | 30 | 0,2316957 | 0,2332197 | 175.820.102 | 5.537.080 | 43,853% |
| 2027 | Fisso | 50 | 0,2316626 | 0,2331642 | 175.813.079 | 5.530.057 | 44,006% |
| 2027 | Adattivo | 50 | 0,2316647 | 0,2331865 | 175.793.806 | 5.510.784 | 44,020% |
| 2027 | Fisso | 100 | 0,2319102 | 0,2333320 | 175.832.497 | 5.549.475 | 43,833% |
| 2027 | Adattivo | 100 | 0,2316665 | 0,2331913 | 175.803.953 | 5.520.932 | 43,975% |

## 6. Verifiche eseguite

Il ricalcolo dei checkpoint fissi ha riprodotto esattamente tutte le righe dell’archivio sulle due coorti per entrambi i semi. La ripartenza da 30 ha replicato loss e CRPS dell’epoca 31 senza alcuno scarto. I controlli sui soli 20 header visibili hanno ritrovato le celle su 172 prefissi campionati, con scarto massimo dei segnali inferiore a 1,82 × 10⁻⁷. Il ricalcolo separato dalle somme giornaliere conferma i 20 IC del confronto a 100 epoche. Le scomposizioni di costo si riconciliano con i totali interi. Sono passati i quattro test mirati e il test del CRPS contro l’enumerazione diretta dei donatori.

## 7. Disegno del confronto

Il [protocollo fissato prima del training](../../outputs/control_exp/lr_schedule/plan.json) separa l’uso delle etichette di fullness da quello dei costi di Bellman. Tutte le date sono UTC e riguardano il parent appena chiuso. L’unico Corpus ammesso è quello Ethereum del paper, UUID `e7b17cfb-320d-4e6c-93c1-06dbc24f312d`, che termina il 22 luglio 2026.

| Ruolo | Periodo | Parent inclusi | Origini |
|---|---|---|---:|
| Training completo | 3 dic 2025 – 17 mag 2026 | 23.936.094–25.118.158 | 1.182.065 |
| Guida del learning rate | 18–24 mag 2026 | 25.118.359–25.168.396 | 50.038 |
| Selezione per costo | 25 mag – 7 giu 2026 | 25.168.597–25.268.763 | 100.167 |
| Replay retrospettivo | 8 giu – 22 lug 2026 | 25.268.964–25.590.029 | 321.066 |

Ho destinato la prima settimana alla guida e le due successive alla selezione per lasciare più giorni al criterio economico. Tra ogni coppia di ruoli rimangono 200 parent esclusi. Al confine interno l’ultimo esito possibile della guida è 25.168.401 e il primo header in ingresso alla selezione è 25.168.578. Ogni input usa i 20 blocchi chiusi da h−19 a h, i target di fullness vanno da h+1 a h+4 e le fee realizzate da h+1 a h+5. Le finestre riservate sono escluse. Entrambi i periodi di validazione erano già stati usati nello studio precedente.

### Stessa rete, stesso budget

La TCN con attività conserva le 74 feature statiche e i quattro profili temporali di fullness, numero di transazioni e priority fee P50/P90. Restano invariati normalizzazione e clipping a ±8, 64 prototipi e relativi donatori, dilatazioni 1, 2 e 4, cross-entropy più 0,25 volte l’MSE ausiliario, AdamW con weight decay 0,0001 e batch di 2.048. Il seme 2027 cambia inizializzazione e shuffle della rete. I prototipi restano quelli del training completo.

Per ciascun seme, la ripresa parte dal relativo `epoch_history/full/activity/s…/e018.pt`. Il [controllo iniziale](../../outputs/control_exp/lr_schedule/audit.json) verifica le impronte del training e dei checkpoint, il contratto del trainer e i contatori di AdamW. A 18 epoche il seme 2026 coincide con il riferimento originale per pesi, normalizzatori, stato dell’ottimizzatore e shuffle. La ricostruzione delle 150.405 decisioni di validazione coincide con l’archivio di ciascun seme.

Il fisso riutilizza la traiettoria archiviata a 0,001. L’adattivo ripristina anche lo stato RNG di Torch e il generatore dedicato allo shuffle. Il codice del fisso genera una permutazione per epoca dal seme e divide in batch consecutivi. Ho rigenerato le permutazioni, verificato gli stati del generatore ai checkpoint e confrontato le impronte delle 82 permutazioni successive alla ripresa con quelle usate dall’adattivo. Le loss coincidono esattamente fino al primo taglio incluso. L’archivio del fisso conserva gli stati ai checkpoint, senza un log diretto di ogni batch.

Ogni epoca ha 578 aggiornamenti, incluso il batch finale parziale. Le due traiettorie passano da 10.404 a **57.800 aggiornamenti** per seme, con 47.396 passi dopo la ripresa. Il budget è espresso in aggiornamenti. L’adattivo richiede anche il calcolo del CRPS a ogni epoca. Ho usato CPU, due thread per fit e PyTorch 2.7.1 come nell’archivio. CUDA e MPS risultavano indisponibili.

### Dal CRPS al blocco scelto

La guida usa la legge della TCN prima del kernel. A ogni orizzonte la softmax assegna un peso a ciascuno dei 64 gruppi, ripartito uniformemente fra le traiettorie del gruppo nel training. Per il valore osservato y, il CRPS è E|X−y| − ½ E|X−X′|, con X e X′ indipendenti sotto la stessa legge. Il [calcolo esatto](../../experiments/math_exp/control_exp/lr_schedule/donors.py) usa distanze fra i donatori, senza sostituire i gruppi con le loro medie. Si calcola la media dei quattro CRPS marginali. La fullness è 2 × gasUsed/gasLimit. Questo score misura la qualità delle marginali e lascia aperta la qualità della dipendenza temporale.

Il CRPS a 18 inizializza il miglior valore. Un calo di almeno 0,00001 aggiorna il riferimento e azzera il contatore. Alla quinta epoca consecutiva senza tale calo il learning rate si dimezza per l’epoca successiva, con limite inferiore 0,00001. Il contatore riparte da zero e il miglior valore si conserva. Nessun arresto anticipato. In [curves.csv](../../outputs/control_exp/lr_schedule/curves.csv), `lr` è il tasso usato e `next_lr` quello successivo. Il fisso dispone del CRPS di guida solo alle quattro epoche archiviate. Le altre celle sono vuote.

Per ogni checkpoint distinto ho ricalcolato sul solo training i due segnali, le soglie e il kernel con 64 × 4 celle per quartile iniziale di prezzo e 32 classi di gas. I segnali sono la media prevista della prima fullness e la media delle tre seguenti. Il CRPS del kernel usa le quattro leggi marginali propagate da quella cella. Il replay riusa il kernel bloccato in selezione. Il [Bellman di Alessio](math_correction.md) è applicato al solo timing con cinque opportunità, tip zero e inclusione certa. La prima fee è nota dal parent. Si invia se il prezzo è al più il costo atteso dell’attesa, comunque all’ultima opportunità. Il quartile iniziale resta fisso nel singolo episodio.

Il costo è la base fee intera del blocco scelto. Il regret sottrae il minimo delle cinque fee, quindi nelle differenze appaiate ha lo stesso Δ e lo stesso IC del costo. L’accuracy richiede la **prima** occorrenza del minimo. Per KAIROS rolling si usano le azioni congelate delle quattro teste con deadline comune, verificate contro l’audit nativo. Il benchmark non espone una legge di fullness confrontabile e i suoi CRPS sono lasciati vuoti.

### Incertezza e riproduzione

Ogni confronto usa gli stessi parent, timestamp e cinque prezzi. Gli IC puntuali al 95% usano 5.000 repliche con blocchi circolari di tre giorni UTC, seme 2026 e ricampionamento appaiato. Ogni replica pesa per numero di origini. Quattordici giorni di selezione equivalgono a meno di cinque blocchi non sovrapposti di tre giorni. Anche sul replay i 45 giorni non sono una conferma indipendente. Gli intervalli sono condizionati ai fit e non correggono per selezione o confronti multipli. I due semi condividono i dati e non sono due repliche del mercato.

Dalla radice di `math-dev`, con la `.venv` locale, il Corpus, i riferimenti congelati e gli artefatti originali di `epoch_history` disponibili, il primo comando ricostruisce o riprende la pipeline. Il secondo esegue i test mirati.

```bash
bash experiments/math_exp/control_exp/lr_schedule/run.sh
PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/test_lr_schedule.py tests/test_epoch_history_training.py
```

I risultati si trovano sotto `outputs/control_exp/lr_schedule/`. Per ciascun seme, `latest.pt` permette di riprendere dall’ultima epoca completata. I checkpoint 30, 50 e 100 dell’adattivo sono separati. La colonna `source` del CSV dei checkpoint individua il Parquet per origine. I percorsi dell’epoca 18 sono condivisi fra i piani dello stesso seme.

- [Piano e scelte congelate](../../outputs/control_exp/lr_schedule/selection.json) · [Controlli sul training e sulla ripresa](../../outputs/control_exp/lr_schedule/training_checks.json) · [Manifest e impronte](../../outputs/control_exp/lr_schedule/manifest.json)
- [Training](../../experiments/math_exp/control_exp/lr_schedule/train.py) · [Kernel e replay](../../experiments/math_exp/control_exp/lr_schedule/evaluate.py) · [Calcolo delle differenze](../../experiments/math_exp/control_exp/lr_schedule/results.py) · [Verifiche](../../experiments/math_exp/control_exp/lr_schedule/verify.py)
