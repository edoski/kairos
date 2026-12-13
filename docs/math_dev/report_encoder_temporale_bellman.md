# Encoder temporali distribuzionali per il Bellman di Alessio

**La TCN selezionata costa 175,901565 Mwei/gas, contro 175,830759 di KAIROS rolling.** Sulle 321.066 origini storiche il delta TCN meno KAIROS è **+70.806 wei/gas**, pari a +0,04027% del costo medio KAIROS. L’IC 95% giornaliero è **[+3.504, +139.223]**. Con blocchi di tre giorni diventa **[−15.111, +163.233]**. Il primo sostiene uno svantaggio storico della TCN; il secondo mostra che la conclusione inferenziale dipende dalla durata dei blocchi. Entrambi i precedenti Bellman sequenziali costano meno della TCN, con intervalli che mantengono lo stesso segno a entrambe le durate. La GRU ha migliorato diversi punteggi probabilistici nei fold, ma ha perso sul costo e si è fermata prima del replay. La serie esplorativa è chiusa.

## Confronto finale a parità di episodi

Ogni riga usa i cinque prezzi interi degli stessi parent dal 25.268.964 al 25.590.029, dall’8 giugno al 22 luglio 2026 UTC. L’invio immediato costa in media 180,142515 Mwei/gas. L’oracolo che conosce l’intero orizzonte paga 170,283022. Il regret è la differenza dal minimo in wei/gas. Il risparmio è la media delle percentuali individuali rispetto all’invio immediato. Il costo in wei assegna più peso economico a un errore nei blocchi cari e resta l’endpoint primario.

| Policy | Costo Mwei/gas | Risparmio % | Primo minimo % | Regret Mwei/gas | Δ vs KAIROS wei/gas |
|---|---:|---:|---:|---:|---:|
| KAIROS rolling | 175,830759 | 2,09788 | 42,47133 | 5,547737 | +0 |
| Bellman sequenziale MLP 32×4 | 175,846203 | 2,09991 | 43,62374 | 5,563181 | +15.444 |
| Bellman raffinato MLP 64×4 | 175,845998 | 2,09712 | 43,60100 | 5,562976 | +15.239 |
| Bellman FVI MLP | 175,932002 | 2,04582 | 43,26026 | 5,648980 | +101.243 |
| Bellman TCN 32×4 | 175,901565 | 2,06282 | 43,22258 | 5,618544 | +70.806 |

Frequenze di invio, in percentuale delle origini.

| Policy | 1° blocco | 2° | 3° | 4° | 5° / deadline |
|---|---:|---:|---:|---:|---:|
| KAIROS rolling | 22,812 | 16,468 | 15,191 | 15,359 | 30,170 |
| Bellman sequenziale MLP 32×4 | 20,542 | 15,451 | 13,941 | 14,152 | 35,915 |
| Bellman raffinato MLP 64×4 | 20,331 | 15,182 | 14,207 | 14,170 | 36,110 |
| Bellman FVI MLP | 19,653 | 15,250 | 13,655 | 15,014 | 36,429 |
| Bellman TCN 32×4 | 20,438 | 14,903 | 14,313 | 14,561 | 35,785 |

Differenze appaiate di costo TCN meno comparatore, in wei/gas. Le 5.000 repliche mantengono insieme le origini di ogni giorno estratto e usano gli stessi giorni per entrambe le politiche.

| Comparatore | Δ TCN | IC 95% giorni | IC 95% blocchi di tre giorni |
|---|---:|---:|---:|
| KAIROS rolling | +70.806 | [+3.504, +139.223] | [-15.111, +163.233] |
| Bellman sequenziale MLP 32×4 | +55.363 | [+28.585, +82.469] | [+28.704, +81.458] |
| Bellman raffinato MLP 64×4 | +55.567 | [+24.325, +86.819] | [+27.009, +84.469] |
| Bellman FVI MLP | -30.437 | [-64.718, +6.456] | [-66.687, +8.427] |

La TCN individua 138.773 primi minimi contro 136.361 di KAIROS, **2.412 in più**. Lo scarto è +0,751 punti di accuracy, IC giornaliero [+0,364, +1,155] e a tre giorni [+0,270, +1,224]. Rispetto alla FVI il risparmio puntuale è 30.437 wei/gas e gli intervalli includono zero. Il campione era già noto dalle esplorazioni precedenti; i risultati storici riguardano il solo candidato congelato. [Azioni e quattro Q per origine](../../outputs/control_exp/temporal_bellman/historical/actions.parquet) · [Tutte le metriche](../../outputs/control_exp/temporal_bellman/historical/scores.csv) · [Tutti gli IC appaiati](../../outputs/control_exp/temporal_bellman/historical/paired.csv)

### Dove nasce il sovracosto

Su 235.118 origini i due metodi scelgono lo stesso blocco. Nelle **44.423** favorevoli, la TCN risparmia in media **7,883 Mwei/gas**. Nelle **41.525** sfavorevoli perde **8,980 Mwei/gas**. Rapportati a tutte le origini, i due contributi sono −1,091 e +1,161 Mwei/gas. La TCN vince più spesso negli episodi in cui le azioni differiscono, ma la perdita media è più grande.

La TCN coglie da sola il minimo 26.426 volte e KAIROS 24.014 volte. Questi due gruppi contribuiscono rispettivamente −730.473 e +764.366 wei/gas al delta complessivo. Le 35.508 origini in cui entrambi mancano il minimo e scelgono blocchi diversi aggiungono +36.913 wei/gas. All’origine la TCN prevede, in media, un margine attesa meno invio di −3,700 Mwei/gas; seguendo la stessa politica dopo un’attesa forzata il margine realizzato medio è −3,400. Il 28,70% delle attese effettivamente scelte **alla prima decisione** risulta costoso ex post, con perdita media condizionata di 11,079 Mwei/gas. [Casi favorevoli e sfavorevoli](../../outputs/control_exp/temporal_bellman/historical/decomposition.csv) · [Margini, opportunità e popolazioni raggiunte](../../outputs/control_exp/temporal_bellman/historical/margins.csv)

| Quartile iniziale di prezzo | N | Δ medio TCN − KAIROS wei/gas | Contributo al delta su tutte le origini |
|---|---:|---:|---:|
| Q1 | 5.828 | −161.030 | −2.923 |
| Q2 | 97.823 | −27.791 | −8.467 |
| Q3 | 147.107 | +127.986 | +58.641 |
| Q4 | 70.308 | +107.569 | +23.556 |

Le soglie provengono dal training. Il principale contributo positivo viene da Q3, seguito da Q4. Il sottoinsieme oltre il 99° percentile del prezzo dà invece un vantaggio puntuale della TCN di 0,952 Mwei/gas per episodio. Contiene solo 453 origini in sei giorni e contribuisce appena −1.343 wei/gas alla media complessiva. Nel terzile inferiore di fullness del parent, il delta è +170.821 wei/gas, contributo +51.479. Per la stabilità temporale la TCN costa meno in 18 giorni su 45; le medie settimanali vanno da −181.215 a +342.014 wei/gas. Questi sottogruppi sovrappongono letture diverse della stessa coorte. Gli IC per regime sono descrittivi. [Regimi con frequenze e IC](../../outputs/control_exp/temporal_bellman/historical/regimes.csv) · [Code del prezzo](../../outputs/control_exp/temporal_bellman/historical/price_tail.csv) · [Risultati giornalieri](../../outputs/control_exp/temporal_bellman/historical/daily.csv)

## Che cosa cambia nella politica

L’origine è la chiusura del parent \(h\). Si può entrare in uno dei cinque blocchi successivi, con inclusione certa, priority zero e invio obbligatorio alla quinta opportunità. In ogni nodo il prezzo immediato \(b_h=B_{h+1}\) è noto dall’header intero. Con una scelta rimasta \(V_1=b_h\). Per \(k=2,\ldots,5\), il solver confronta \(b_h\) con \(Q_k=E[V_{k-1}(S')\mid S_h]\), prende il minimo e invia in parità. KAIROS usa le sue quattro teste rolling pubblicate. L’accuracy riguarda il **primo** blocco al minimo, il costo primario è la media aritmetica della fee realizzata per origine. Un Mwei/gas equivale a un milione di wei/gas. [Modello di Alessio](math_correction.md) · [Audit della cascata KAIROS](audit_policy_timing_bellman.md)

Le reti temporali osservano gli ultimi 20 blocchi. Per blocco ricevono fullness, log della base fee e del gas limit, attività, intervallo dal predecessore, P50/P90 delle priority fee già osservate, indicatore di blocco vuoto e gas per transazione. Ricevono a parte il prezzo del parent, il prezzo immediato ricavato dall’header e le coordinate cicliche di calendario e dei periodi di 60 e 300 secondi. Il raggruppamento di quattro blocchi per token conserva tutti i valori e il loro ordine. La TCN applica tre blocchi residuali causali con dilatazioni 1, 2 e 4 **in token**. La GRU legge i cinque token in sequenza. Le due reti uniscono l’ultimo stato alle statiche e usano una testa densa 96→64. Normalizzazioni e donatori provengono dal rispettivo prefisso. Il confronto con la MLP include la diversa rappresentazione delle feature storiche. [Input osservabili](../../experiments/math_exp/control_exp/temporal_bellman/data.py) · [Encoder e loss](../../experiments/math_exp/control_exp/temporal_bellman/encoders.py)

Per ogni parent la softmax restituisce 64 probabilità. Per ottenere una traiettoria dalla legge si sceglie un cluster con quelle probabilità, poi si considera un donatore uniforme al suo interno, con **tutte e quattro** le sue fullness consecutive. Questa costruzione conserva supporto e dipendenza empirica dentro ciascun cluster. Le metriche integrano questa distribuzione senza campionamento. La loss originale somma cross-entropy e 0,25 MSE delle quattro teste ausiliarie. La loss congiunta aggiunge 0,25 volte l’errore quadratico medio tra il variogramma previsto e osservato, per le sei coppie di orizzonti e con esponente ½. Anche la loss originale apprende classi di traiettorie congiunte.

Nel Bellman entrano due proiezioni della legge, \(E[X_1]\) e \(E[(X_2+X_3+X_4)/3]\). In ciascuna delle quattro fasce del prezzo di origine il training conta la coppia **marca del prossimo header, nuovo stato predittivo**. Il solver integra deterministicamente queste transizioni. Per la parte affine dalla fee, un limite sull’errore intero certifica il segno del confronto; in caso ambiguo il codice integra i prezzi interi. Dopo ogni attesa si osserva il nuovo header e si ricalcola il segnale dell’encoder. La fascia iniziale rimane fissa. Due distribuzioni congiunte diverse possono quindi generare la stessa decisione. Una variazione nelle code o nella dipendenza può lasciare inalterate le due proiezioni o la rispettiva cella. [Kernel e replay](../../experiments/math_exp/control_exp/temporal_bellman/kernel.py)

## Selezione cronologica e budget

| Ruolo | Origini di fit | Origini di misura | Funzione |
|---|---:|---:|---|
| Fold 1 | 295.516 | 295.316 | Primo confronto di tutte le configurazioni |
| Fold 2 | 591.032 | 295.316 | Secondo confronto di tutte le configurazioni |
| Sviluppo separato | 886.548 | 295.317 | Candidato già nominato e MLP sulla stessa griglia |
| Refit finale e storico | 1.182.065 | 321.066 | Un solo nuovo replay, successivo al freeze |

Al confine di ciascun quarto sono escluse 200 origini. Per ogni prefisso tutte le reti condividono il codebook disponibile a quella data e gli stessi donatori. Il refit usa il codebook completo dell’esperimento originale. La validation ufficiale di 150.405 origini è esclusa dall’intera selezione. Lo sviluppo appartiene al training del paper ed è stato usato da studi precedenti. È separato dalle decisioni di tuning della serie temporale. Anche il confronto KAIROS sull’ultimo quarto è descrittivo, perché i pesi del paper sono addestrati sul training ufficiale. [Protocollo registrato](protocollo_encoder_temporale.md) · [Manifesto iniziale](../../outputs/control_exp/temporal_bellman/preregistration.json)

Le capacità a 20 lag sono 17.828 parametri per la MLP, 17.986 per la TCN (+0,89%) e 17.756 per la GRU (−0,40%). Ogni nuovo fit percorre tutte le origini 18 volte, batch 2.048, AdamW e seed 2026. Si è usata la CPU rilevata da PyTorch 2.7.1, con due thread per fit e checkpoint a ogni epoca. Le due griglie riutilizzano gli stessi pesi di rete. L’ordine usa la somma dei costi divisa per il numero totale di origini. Entro 1.000 wei/gas dal minimo, decide il peggiore scarto di fold contro la MLP a griglia identica. Tutti gli scarti di seguito sono candidato meno riferimento. [Pesi e log di training](../../outputs/control_exp/temporal_bellman/checkpoints/) · [Graduatoria con somme e numerosità](../../outputs/control_exp/temporal_bellman/ranking.csv)

| Encoder | Loss | Griglia | Costo aggregato Mwei/gas | Δ vs MLP fold 1 wei/gas | Δ vs MLP fold 2 wei/gas |
|---|---|---|---:|---:|---:|
| TCN | originale | 32×4 | 191,248304 | -249.248 | +47.306 |
| TCN | originale | 64×4 | 191,263075 | -201.213 | +50.665 |
| TCN | con variogramma | 64×4 | 191,294913 | -83.676 | -3.197 |
| TCN | con variogramma | 32×4 | 191,304663 | -91.676 | +2.452 |
| GRU | con variogramma | 64×4 | 191,497321 | +238.511 | +79.432 |
| GRU | originale | 32×4 | 191,501034 | +238.044 | +65.473 |
| GRU | con variogramma | 32×4 | 191,504306 | +215.885 | +94.177 |
| GRU | originale | 64×4 | 191,519899 | +277.963 | +85.137 |

La TCN originale 32×4 vince la graduatoria aggregata. Fra le alternative, la TCN con variogramma 64×4 batte di poco la propria MLP in entrambi i fold, con un costo aggregato superiore a quello della TCN nominata di circa 46.609 wei/gas. La GRU originale migliora il CRPS in entrambi i fold (0,252347 e 0,259658 contro 0,252804 e 0,259856 della MLP). Migliora anche il variogram score medio e il Brier congiunto, pur pagando di più su entrambe le griglie in entrambi i periodi. I dati separano la qualità della distribuzione predetta dal valore economico dello stop risultante.

Per la TCN nominata, il costo migliora nel primo fold e peggiora nel secondo; il CRPS migliora nel secondo e peggiora nel primo. Il criterio preregistrato per estendere la storia a 50 o 100 lag richiedeva entrambe le riduzioni in entrambi i fold. Il confronto si è quindi chiuso a 20 lag. L’intervento su questa serie riguarda la rappresentazione temporale, con λ economico pari a zero. I precedenti controlli con λ=0 e λ>0 sono riportati nella tabella delle famiglie. LSTM, leggi continue e maggiore capacità restano questioni empiricamente aperte. [Esito del criterio sui lag](../../outputs/control_exp/temporal_bellman/lag_gate.json) · [Nomina antecedente allo sviluppo](../../outputs/control_exp/temporal_bellman/nomination.json)

## Sviluppo separato

Sul quarto riservato la TCN paga **603,428977 Mwei/gas**, contro **603,352107** della MLP 32×4. Lo scarto è **+76.870 wei/gas**, IC 95% giornaliero [−234.520, +395.668] e a blocchi di tre giorni [−354.747, +516.894]. Costa meno in 17 dei 42 giorni e di più negli altri 25. Nelle 37.038 origini con offset diverso guadagna in media 28,798 Mwei/gas nelle 18.273 favorevoli e perde 29,252 nelle 18.765 sfavorevoli. Il quartile superiore di prezzo del prefisso contiene 232.369 delle 295.317 origini di sviluppo. Da solo contribuisce +77.449 wei/gas al delta complessivo. KAIROS paga 600,100427 Mwei/gas in questo segmento del suo training. [Azioni appaiate e IC](../../outputs/control_exp/temporal_bellman/results/development/paired.csv) · [Controllo KAIROS sul training](../../outputs/control_exp/temporal_bellman/results/development/kairos.json)

Anche le diagnostiche danno un risultato verificabile. Il CRPS medio della legge dei donatori passa da 0,219271 per la MLP a 0,220088 per la TCN. Il variogram score passa da 0,079963 a 0,080914. Il CRPS della **legge propagata dal kernel** è più vicino tra i due modelli, 0,220583 e 0,220736. Alla prima opportunità il bias medio della continuazione rispetto al costo realizzato dopo un’attesa forzata è −12,786 Mwei/gas per la MLP e −13,670 per la TCN. Tra le attese effettivamente scelte lungo l’episodio, la quota risultata costosa ex post è rispettivamente 34,248% e 34,339%, con perdita media condizionata di 32,058 e 32,333 Mwei/gas. La singola fee realizzata dopo un’attesa contiene rumore di mercato. Questi scarti misurano la policy sul campione e il bias medio; una singola attesa sfavorevole può essere stata ottimale ex ante. [Calibrazione, dispersione, dipendenza e margini per regime](diagnostica_encoder_temporale.md)

## Riproduzione

Dalla radice del progetto, il comando seguente verifica pesi, kernel, ricevuta e artefatti firmati. Il notebook eseguito legge i risultati e ricostruisce le metriche economiche dalle azioni. Il comando con argomento `all` riproduce le fasi in una copia con dati e archivi originali; quando trova il freeze e la ricevuta validi verifica gli output esistenti. I dati pubblicati del paper e i precedenti checkpoint locali sono prerequisiti. [Driver completo](../../experiments/math_exp/control_exp/temporal_bellman/run.py) · [Notebook eseguito](../../experiments/math_exp/control_exp/temporal_bellman/analysis.ipynb) · [Freeze](../../outputs/control_exp/temporal_bellman/freeze.json) · [Ricevuta del replay](../../outputs/control_exp/temporal_bellman/historical/replay.json)

```bash
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m experiments.math_exp.control_exp.temporal_bellman.run verify
```

I test alterano l’intero suffisso futuro di header sintetici, seguono entrambi gli encoder fino a Q e controllano ogni decisione già osservabile. Coprono la dipendenza a marginali uguali, il campo ricettivo, la ripresa da checkpoint, l’integrazione sul kernel congelato, la deadline e gli intervalli appaiati. I due refit del kernel sui segnali originali riproducono esattamente soglie di prezzo, marche intere, conteggi e probabilità archiviate. Una ricostruzione indipendente verifica le decisioni e gli intervalli sullo storico. [Test end-to-end con suffisso alterato](../../tests/test_temporal_causal_pipeline.py) · [Test del solver](../../tests/test_temporal_kernel.py) · [Verifica finale sulle azioni](../../outputs/control_exp/temporal_bellman/verification_historical.json)

La suite del progetto ha superato 337 test nell’ambiente principale. I due test storici di boosting e foresta che richiedono scikit-learn sono passati separatamente nell’ambiente di ricerca con scikit-learn 1.7.1. Ruff sul nuovo codice e notebook e Vulture sulla configurazione di progetto sono passati. L’audit indipendente ha verificato 181 impronte nel freeze, i 10 artefatti della ricevuta storica, cinque politiche, dieci coppie e tutti gli intervalli, con zero differenze negli offset ricostruiti. [Suite principale](../../outputs/control_exp/temporal_bellman/logs/test_suite_final.log) · [Verifiche scikit-learn](../../outputs/control_exp/temporal_bellman/logs/test_sklearn.log)

## Conclusioni per Alessio

- **Risultato positivo.** Una GRU di capacità comparabile alla MLP può migliorare la distribuzione predetta sui due fold. La policy temporale selezionata anticipa più primi minimi di KAIROS nello storico. I dati separano così due effetti misurabili, previsione e scelta economica.
- **Risultato negativo.** La TCN supera la MLP di controllo in un solo fold, costa di più nello sviluppo separato e costa di più di KAIROS e dei due Bellman sequenziali sullo storico. La loss con variogramma non produce il minor costo aggregato. L’ultimo esperimento non fornisce evidenza di un vantaggio economico di un encoder temporale a questa capacità.
- **Limiti.** Un solo seed di ottimizzazione, un Corpus Ethereum, finestre sovrapposte, cambiamenti nel prezzo e 45 giorni di replay. Gli intervalli descrivono variabilità temporale condizionata ai pesi congelati. I due segnali e la griglia comprimono la legge appresa. I risultati non identificano separatamente quanto dipenda dalle feature, dall’encoder o dalla compressione, né misurano il comportamento con priority e inclusione incerta. Lo sviluppo è separato dal tuning corrente; il test storico era già conosciuto. Le finestre mempool restano riservate.
- **Conferma.** Sul Corpus finalizzato **1° gennaio–14 febbraio 2027 UTC** i cinque Bellman congelati sono confrontati con KAIROS. Il criterio primario richiede un estremo superiore strettamente negativo dell’IC bilaterale individuale al 99%, con controllo Bonferroni al 5% sulla famiglia e bootstrap per giorno. Il risultato indipendente sarà disponibile dopo l’acquisizione del periodo completo. [Protocollo 2027 e comando](conferma_encoder_temporale_2027.md)

**Domande per la discussione**

1. L’oggetto della decisione applicativa rimane il costo medio assoluto in wei/gas? In questo campione l’accuracy e la perdita economica condizionata portano a giudizi diversi.
2. Quanta informazione utile alla soglia stop/attesa sopravvive nei due segnali? La GRU migliora diversi punteggi dei donatori ma perde nel passaggio alla decisione. L’esperimento non attribuisce causalmente questa inversione alla compressione.
3. Quanto peso dare alle discontinuità di regime e alle settimane che concentrano le perdite? Il diverso esito inferenziale a uno e tre giorni è già visibile prima della conferma.
4. Quale conclusione trarrebbe il team se i cinque IC simultanei del 2027 includessero zero? Per il protocollo vorrebbe dire che nessuno dei cinque ha dimostrato superiorità su KAIROS su quella finestra. Per la componente di inclusione servirà una valutazione distinta.

La [tabella conclusiva di tutte le famiglie](famiglie_timing_bellman.md) identifica regola di decisione, popolazione e unità dal confronto autoregressivo Student-t/Beta fino a questo replay.
