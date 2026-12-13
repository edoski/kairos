# Errore della fullness e valore del timing

Il [report](../../../../docs/math_dev/report_errore_predittivo.md) e il [protocollo](protocol.md) accompagnano il replay sul branch locale `math-dev`, HEAD `ac7e1a77ad48e427257387f2b83bf16fdac6783b`. Il codice degli esperimenti preesistenti e gli archivi locali sono necessari oltre a quel commit.

## Riproduzione

Dalla radice del progetto con la venv locale (Python 3.11.15, Torch 2.7.1, CPU Apple Silicon), eseguire

```sh
sh experiments/math_exp/control_exp/predictive_error/run.sh
```

Il driver riutilizza le fasi già chiuse in `outputs/control_exp/predictive_error` e ricalcola tabelle e grafici dagli esiti individuali verificati tramite SHA-256. Per un nuovo fit dalla prima epoca usare una copia separata della radice, con la sola directory di questo nuovo esperimento sotto `outputs/control_exp` inizialmente assente. I dati e i vecchi checkpoint vanno conservati. Il pacchetto di consultazione comprende le tabelle e le impronte della corsa locale. La ricostruzione delle evidenze individuali richiede gli input del progetto.

1. `audit.py` verifica il Corpus Blockweaver Ethereum originale (UUID `e7b17cfb-320d-4e6c-93c1-06dbc24f312d`, SHA-256 `4a8482552e3730ad68243a042eaa92b112450b36411f11a18947e9682d2e62e0`), i due manifesti e gli esiti di validation e testing. Ricostruisce le quattro teste da `app/assets/models` tramite `distributional_bellman.study.benchmark`. Ogni testa 5, 4, 3, 2 avanza un blocco soltanto sul voto per l’ultima opportunità. In ogni caso passa alla testa più corta.
2. `train.py` esegue il test sintetico, i controlli di causalità e un fit per ogni prefisso. `temporal_bellman.data.prefix_codebook` verifica i checkpoint MLP e le medie dei donatori al cutoff. `temporal_bellman.encoders.fit_encoder` salva a ogni epoca pesi, normalizzatori e stato dell’ottimizzatore. Due thread Torch, batch di 2.048, 18 epoche, seed 2026. L’inferenza storica delle TCN ricarica esclusivamente i due checkpoint di validation. Anche i riferimenti per i momenti sono fittati soltanto sul prefisso di training.
3. `evaluate.py` costruisce le transizioni empiriche tramite `distributional_bellman.research_kernel.fit_model` solo sul training e controlla ogni offset con due percorsi di replay. Verifica gli offset MLP su tutti i fold. Sul training completo controlla l’uguaglianza di ogni massa con il kernel 64×4 salvato. La selezione registra somme intere, impronte e vincitore in `selection.json` prima del replay storico.
4. `reduce.py` legge `evidence.npz` e `moments.npz` per ciascun fold. Le chiavi di stato rinviano alle distribuzioni marginali e ai sei momenti congiunti salvati. Verifica di nuovo costi archiviati, selezione, vecchia CRPS e scomposizione dei cambi. `plots.py` genera le tre figure.

## Identità, tempi e coorti

I percorsi degli archivi seguenti partono da `outputs/control_exp`. La MLP di `distributional_bellman/fit_64.pkl` ha SHA-256 `a95a5e45b6072bd166ec86eb28c2dd9487b93e85dcddf6ffe874a5cb6870534e`. La sua testa probabilistica assegna pesi a 64 cluster di vettori di quattro fullness di training. Il primo freeze `distributional_bellman/combination_64_price.pkl` usa 32×4 stati per fascia di prezzo. `distributional_refinement/winner.pkl` usa 64×4 (`q64x4`). Lo stato deriva dalla media prevista della prossima fullness e dalla media dei tre passi successivi. Le soglie dei quartili della fee immediata sono 40.966.708, 88.980.431 e 189.159.886 wei/gas. La fascia iniziale resta fissa nell’episodio. Ogni transizione associa una delle 32 fasce di gas allo stato successivo. Le due griglie storiche sono riferimenti già congelati.

| Finestra UTC dei parent nel 2026 | Training dal 03/12/2025 | Origini valutate | Δ MSE TCN con attività vs 64×4 | Δ wei/gas vs 64×4 |
|---|---:|---:|---:|---:|
| 14 gen – 24 feb | 295.516 | 295.316 | −0,000313 | +156.086 |
| 24 feb – 6 apr | 591.032 | 295.316 | −0,000412 | −98.044 |
| 6 apr – 17 mag | 886.548 | 295.317 | +0,000150 | +72.227 |
| 18 mag – 7 giu, selezione | 1.182.065 | 150.405 | −0,000219 | −81.811 |
| 8 giu – 22 lug, storico | 1.182.065 | 321.066 | −0,000374 | −29.317 |

Primo fold usato per lo smoke test. La separazione di 200 parent precede ogni valutazione e protegge sia i target fino a h+5 sia la storia successiva da h−19. Lo storico mantiene il training fino al 17 maggio, con la validation e altri 200 parent prima del replay. Le prime tre finestre ricadono nel training di KAIROS, perciò il confronto con le teste pubblicate compare solo negli ultimi due periodi. I fold interni del **2026** sono parte del training già esaminato. La conferma indipendente del **2027** è esclusa.

Il primo parent storico è 25.268.964 alle 00:00:11 UTC dell’8 giugno. L’ultimo è 25.590.029 alle 18:22:23 UTC del 22 luglio, ultimo esito alle 18:23:23. Gli indici usano altezze contigue e timestamp crescenti. Si contano 1.237 intervalli tra parent superiori a 12 s. Non si presume una cadenza esatta. Ogni header a h determina la fee intera di h+1. I prezzi fino a h+5 sono verificati con l’aggiornamento EIP-1559. Al passo successivo il nuovo parent è usato solo dopo avere atteso.

La regola è quella inattiva di [Alessio](../../../../docs/math_dev/math_correction.md), con inclusione certa alla prima sottomissione e priority zero. Per k opportunità residue,

$$
V_1(s)=B_{next}(s),\qquad V_k(s)=\min\{B_{next}(s), E[V_{k-1}(S')\mid s]\}.
$$

In parità si invia. Il blocco 5 è obbligatorio. L’accuracy richiede il primo minimo sui cinque interi. Il regret è la fee scelta meno quel minimo. L’oracolo usa informazione futura e serve solo allo scoring.

## Informazione e interpretazione

Le 74 colonne sono nell’ordine di `paper_ml_prototypes.inputs` e `paper_ml_features.feature_names`. Comprendono le 20 fullness, prezzi parent e prossimo, gas limit, intervallo, stato vuoto, gas per transazione, conteggio, P50, P90 e spread delle tip, ritardi 1, 2, 4, 8 di conteggio e tip, riepiloghi sulle ultime 4, 12, 20 osservazioni, ora, giorno settimanale e cicli di 60 e 300 secondi. Il ramo temporale TCN riusa le stesse 20 fullness. L’unico gruppo aggiunto è la sequenza ordinata completa di log1p del conteggio e delle due tip in ciascuno dei 20 blocchi, con peso di gas per i percentili del Corpus. I canali corrispondenti sono azzerati nel controllo a parità di informazione. Nessuna osservazione mempool è necessaria. I riepiloghi non consentono di ricostruire tutte le posizioni della sequenza. La differenza fra TCN misura l’effetto empirico dell’accesso a questi profili con lo stesso metodo di training, inclusa la rappresentazione ridondante di alcuni ritardi. La TCN preesistente aveva altri ingressi, quindi si riusa la sua architettura e si rifanno i fit.

Per ogni passo j da 1 a 4, $Y_j=2g_{h+j}/L_{h+j}$ e, per $f_j$ misurabile rispetto all’informazione $F$,

$$
 E[(Y_j-f_j)^2]=E[\operatorname{Var}(Y_j\mid F)]+E[(E[Y_j\mid F]-f_j)^2].
$$

I momenti riguardano le 74 colonne osservabili di partenza. Il solver conosce anche il prezzo in wei e la TCN estesa usa anche i tre profili. La decomposizione si applica separatamente a ciascun insieme informativo. Nessuna stima del rumore è trasferita tra insiemi diversi.

Le due regressioni stimano $E[Y_j-1\mid F]$ ed $E[(Y_j-1)^2\mid F]$ con training passato e valutazione successiva. La media del secondo momento centrato meno il quadrato del primo è il riferimento di varianza. Ridge con penalizzazione 0,001 e rete 74→64→8 a otto epoche sono diagnostiche fisse. Nessuna delle due determina un’offerta. Nel sintetico con 80.000 righe di train, 200 di intervallo e 20.000 di verifica la varianza condizionale nota è $v_j(1+0,4 X_2)$ con segno casuale $X_2$ e $v_j$ pari a 0,12, 0,14, 0,16 e 0,18.

| Passo storico | Ridge [IC 95%] | MLP dei momenti [IC 95%] | MSE residuo della MLP |
|---|---:|---:|---:|
| 1 | 0,16548 [0,15729 a 0,17446] | 0,16056 [0,15484 a 0,16719] | 0,15991 |
| 2 | 0,19070 [0,18355 a 0,19865] | 0,19111 [0,18496 a 0,19829] | 0,17860 |
| 3 | 0,19474 [0,18796 a 0,20234] | 0,19238 [0,18560 a 0,20025] | 0,18034 |
| 4 | 0,19609 [0,18953 a 0,20356] | 0,19553 [0,18909 a 0,20307] | 0,18080 |

Al primo passo il 4,93% delle coppie di momenti ridge e lo 0,37% delle coppie MLP violano i limiti di una variabile su [0,2]. Restano visibili nelle tabelle. Negli ultimi tre passi il residuo medio quadratico della MLP è inferiore alla propria stima di varianza anche considerando l’IC appaiato. L’instabilità compare già nello sviluppo. Al quarto passo la differenza passa da +0,00263 nel secondo fold a −0,02221 nel terzo. Nello storico 42 origini hanno almeno una feature oltre gli estremi univariati di training. Questo controllo non garantisce il supporto congiunto in 74 dimensioni. Il cross-fitting cronologico protegge dall’uso dei target futuri ma lascia errore di specificazione, drift e incertezza sui pesi. La quota effettivamente attribuibile al rumore resta **non identificabile con questi dati**.

## Lettura delle tabelle

I nomi `first`, `base`, `tcn` e `activity` identificano rispettivamente MLP 32×4, MLP 64×4, TCN con informazione iniziale e TCN con attività. Le differenze sottraggono `ref` da `arm`. Gli intervalli sono percentili su 5.000 estrazioni circolari di tre giorni UTC appaiate, seed 2026, ponderate per numero di origini. Per i costi c’è anche il controllo su giorni singoli. Sono intervalli descrittivi a modello fisso, senza correzione per selezione o molteplicità.

- `forecast.csv`, `joint.csv`, `paired_forecast.csv` e `calibration.csv` valutano la legge del kernel propagato dalla radice. La CRPS discreta vale $E|Z-y|-E|Z-Z'|/2$. L’ECE usa dieci fasce fisse per $P(Y_j\le1)$. Il variogram score media sulle sei coppie gli errori quadratici di previsione di $|Y_i-Y_j|^{1/2}$ sotto la legge congiunta. In `paired_forecast`, h=0 indica la media sui quattro passi o il punteggio congiunto.
- `audit_forecast.csv` distingue la quadratura storica dalla CRPS esatta. Le discrepanze dall’archivio a metrica invariata sono inferiori a 10⁻¹². `audit_validation.json` e `audit_testing.json` documentano zero divergenze di offset, margini iniziali disponibili e valori attesi.
- `cost.csv`, `paired_cost.csv`, `daily.csv`, `root.csv`, `margins.csv` e `first_change.csv` distinguono l’azione iniziale, il blocco finale e la prima divergenza su una storia comune. Il margine di riferimento è il costo di attendere meno la fee già nota, diviso per la fee. `near` indica valore assoluto sotto 0,002. Gli IC sui soli cambi condizionano sull’evento di disaccordo. Le differenze realizzate includono anche le decisioni successive.
- `support.csv` conta gli esiti congiunti al primo passo per fascia. `compression.csv` e `compression_gap.csv` confrontano metà alta e bassa della deviazione standard fra medie dei prototipi, pesata con le probabilità della stessa rete. La mediana è di training, separata per stato e fascia. Nella valutazione entrambe le metà hanno gli stessi pesi aggregati di stato sui soli stati comuni. Gli IC mantengono questa ponderazione fissa. Una maggiore dispersione può riflettere eterogeneità residua e volatilità, senza identificare la perdita causata dalla compressione.
- `splits.csv`, `cohort.csv`, `noise.csv`, `noise_gap.csv` e `synthetic.csv` documentano tempi, numerosità, supporto e verifiche sui momenti.
