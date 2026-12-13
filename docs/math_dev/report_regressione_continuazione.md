# Bellman con regressione della continuazione nel timing di Ethereum

**Il Bellman con regressione diretta costa più di KAIROS rolling sullo storico.** La MLP FVI con target relativo e 81 feature, selezionata tra 18 candidati eleggibili, paga **175,932002 Mwei/gas** contro **175,830759**. La differenza appaiata è **+101.243 wei/gas** (+0,05758% del costo medio KAIROS). L’IC 95% giornaliero è **[+29.575, +174.884]** e quello a blocchi di tre giorni **[+18.177, +197.497]**. L’evidenza retrospettiva sostiene uno svantaggio di costo in questo periodo. La rete trova 2.533 primi minimi in più di KAIROS, ma nei casi sfavorevoli perde più wei di quanti ne recuperi nei casi favorevoli. [Decisioni individuali](../../outputs/control_exp/continuation_bellman/decisions_testing.parquet) · [Confronti appaiati](../../outputs/control_exp/continuation_bellman/paired_testing.csv)

## Domanda e disegno

Il confronto riguarda la fee pagata per unità di gas quando si può scegliere fra i prossimi cinque blocchi. Il costo di scegliere il blocco \(h+j\) è la sua base fee in wei/gas. L’inclusione è certa nel blocco scelto e la priority fee pagata è zero. Dopo ogni attesa si osserva il nuovo parent e si dispone di un’opportunità in meno. La metrica primaria è la media aritmetica dei costi individuali. L’accuracy è la quota di origini in cui il blocco scelto è il **primo** a realizzare il minimo dei cinque prezzi. [Preregistrazione](protocollo_regressione_continuazione.md) · [Manifesto eseguibile](../../outputs/control_exp/continuation_bellman/preregistration.json)

KAIROS rolling usa le quattro teste originali del paper, con orizzonti 5, 4, 3 e 2. Avanza di un parent quando la testa sceglie la propria classe terminale, rispettando la deadline fissata all’inizio dell’episodio. I Bellman confrontano a ogni decisione il prezzo certo con il costo condizionato di attendere. I tre riferimenti sono le azioni già congelate dall’esperimento precedente e abbinate per altezza, timestamp e tutti e cinque i prezzi. [Audit delle policy](audit_policy_timing_bellman.md) · [Confronto 32×4 e 64×4](raffinamento_bellman_sequenziale.md)

### Che cosa apprendono FVI e LSMC

Dall’header chiuso al tempo \(t\) si ricava con aritmetica intera EIP-1559 \(b_t=B_{t+1}\). Il modello osserva questo prezzo e le covariate causali \(x_t\). Il valore con una sola opportunità è \(V_1=b_t\). Con \(k\) opportunità la decisione è inviare se \(b_t\leq \widehat Q_k(S_t)\), altrimenti attendere. Il confronto numerico usa la tolleranza del precedente solver, 16 epsilon di macchina sulla scala del prezzo. Il valore previsto è \(\min(b_t,\widehat Q_k(S_t))\). [Modello di Alessio](math_correction.md) · [Regressione backward e replay](../../experiments/math_exp/control_exp/continuation_bellman/backward.py)

| Passo | Target FVI a partire dal parent \(t\) | Target LSMC a partire dallo stesso parent |
|---|---|---|
| \(k=2\) | Prezzo osservato \(b_{t+1}\) | Lo stesso prezzo |
| \(k=3,4,5\) | \(\min\{b_{t+1},\widehat Q_{k-1}(S_{t+1})\}\) | Fee pagata dopo un’attesa obbligata, applicando la policy appresa con \(k-1\) opportunità |

Entrambi approssimano la ricorsione \(Q_k(s)=E[V_{k-1}(S')\mid s]\). FVI sostituisce una continuazione futura con una previsione. Vicino alla soglia, la concavità del minimo può trasformare un errore centrato in un bias verso il basso. LSMC campiona il costo della politica futura effettivamente appresa. A politica fissata il target è centrato sul valore di quella politica, che può costare più della politica ottima. Contiene inoltre il rumore dell’intera traiettoria fino allo stop. Il cross-fitting rende misurabili questi effetti senza riutilizzare i residui in-sample dei regressori inferiori per decidere sugli stessi esempi.

La variante normalizzata regredisce \((Y-b_t)/b_t\). Dato che \(b_t>0\) è noto, \(b_t[1+E((Y-b_t)/b_t\mid S_t)]=E(Y\mid S_t)\). In particolare, per FVI il *rapporto* del target al parent è

\[
\frac{Y_{k,t}}{b_t}=\frac{b_{t+1}}{b_t}\min\!\left(1,\frac{\widehat Q_{k-1}(S_{t+1})}{b_{t+1}}\right).
\]

L’implementazione ricostruisce prima la quantità in wei al figlio e poi la divide per il prezzo del parent. Prezzi immediati e costi realizzati sono interi. Per i modelli su costo e differenza assoluti, l’unità numerica di lavoro è il Mwei, riconvertito in wei prima del confronto. Tutti i fit usano loss quadratica. Con un peso positivo dipendente solo dallo stato la media condizionata ideale è la stessa. Nella classe di modelli finita cambia quali errori il fit considera più costosi. Con target relativo e peso \(b_t^2\) il quadrato del residuo corrisponde al quadrato dell’errore assoluto in wei. La selezione economica assegna uguale peso a ogni origine. [Trasformazioni e test dei rapporti](../../tests/test_continuation_backward.py)

### Origini, informazione e protezione temporale

| Ruolo | Origini | Altezze inclusive dei parent | Uso |
|---|---:|---|---|
| Training | 1.182.065 | 23.936.094–25.118.158 | Addestramento e tre confronti cronologici interni |
| Validation | 150.405 | 25.118.359–25.268.763 | Un ranking su costo realizzato |
| Storico | 321.066 | 25.268.964–25.590.029 | Replay del solo modello selezionato e tre riferimenti |

Fra i ruoli vi sono 200 parent esclusi. Le origini sono contigue entro ciascun ruolo. Per ogni parent si è confrontato il prezzo calcolato dall’header con quello del blocco figlio. I modelli utilizzano al massimo 20 blocchi di storia e cinque opportunità. Nel training ogni banco di regressori dei fold usa origini che precedono il primo parent valutato di oltre 25 blocchi. Le frontiere dei fold cadono allo 0, 2,5, 5, 10, 20, 40, 65, 82 e 100% del training. Le quattro regressioni finali utilizzano rispettivamente **1.182.065, 1.152.514, 1.122.962 e 1.063.859** origini. Le esclusioni iniziali servono ad avere predizioni fuori campione del passo inferiore. I due controlli con target in-sample hanno esattamente lo stesso supporto per orizzonte. [Dataset](../../experiments/math_exp/control_exp/continuation_bellman/data.py) · [Audit dei singoli fit](../../outputs/control_exp/continuation_bellman/development/)

I tre segmenti interni misurano il comportamento prospettico di regressioni di continuazione congelate rispettivamente al 40%, 65% e 82%. All’interno di questi segmenti i segnali di fullness possono aggiornarsi usando soltanto osservazioni passate e purgate. In validation e nello storico sia i segnali sia le regressioni restano completamente congelati per l’intero periodo. Questo distingue le condizioni dei controlli interni da quelle di impiego finale.

| Stato | Input misurabili al parent | Colonne |
|---|---|---:|
| Minimo | Prezzo noto in Gwei e logaritmo, fullness corrente su scala 0–2 | 3 |
| Segnali ridge | Stato minimo più previsioni della prossima fullness e della fullness media dei passi 2–4 | 5 |
| Storico | Segnali ridge più tutti gli input del modello a 64 prototipi, inclusi storia, attività, prezzi e calendario | 77 |
| Arricchito | Storico più volatilità dei rendimenti della fee, scarti recenti del prezzo, del numero di transazioni e del gas per transazione | 81 |
| Segnali a 64 prototipi | Stato minimo e le due coordinate del precedente encoder, ristimato su prefissi durante il training | 5 |

In validation le due coordinate a 64 prototipi riproducono quelle archiviate entro \(6\times10^{-8}\) sulla scala di fullness. Il confronto con i kernel reali condivide quei segnali e i cinque prezzi. La nuova regressione può anche utilizzare la fullness corrente e il prezzo aggiornato a ogni parent. I kernel 32×4 e 64×4 conservano il quartile di prezzo iniziale dell’episodio. L’esperimento con legge simulata fissa separa l’errore dell’approssimazione numerica dalle differenze informative e di legge nel mercato reale. [Encoder temporali](../../experiments/math_exp/control_exp/continuation_bellman/data_prototype.py) · [Verifica numerica completa](verifica_numerica_continuazione.md)

### Capacità, loss e controllo numerico

L’esperimento confronta ridge con intercetta, boosting istogrammato a 48 alberi e MLP con due strati nascosti di 64 e 32 unità e 12 epoche complete per regressione. La MLP standard stima separatamente le continuazioni dei quattro orizzonti. Nella variante multitask, a ogni passo da 3 a 5 una testa ausiliaria sullo stesso tronco predice anche il target a un passo. Il suo peso è 0,25 dopo standardizzazione dei target. Questa costruzione condivide una rappresentazione tra due compiti mantenendo l’ordine backward e i target temporali fuori campione. Una singola rete addestrata insieme a target prodotti dalle sue stesse teste durante l’ottimizzazione avrebbe una dipendenza diversa. La batteria preregistrata verifica una rappresentazione continua della storia attraverso le MLP. Una TCN o GRU e un’eventuale maggiore profondità restano fuori dal confronto empirico. [Parametri e regressori](../../experiments/math_exp/control_exp/continuation_bellman/models.py)

Nel processo simulato la legge è esattamente quella appresa dal vecchio 32×4, con le quattro fasce originarie e aggiornamento intero della fee. Aumentando da 8.192 a 262.144 traiettorie di fit per fascia, l’RMSE di \(Q_5\) passa da **74,16 a 12,21 punti base** per FVI e da **114,13 a 19,32** per LSMC. Nell’esperimento più grande l’offset concorda con quello del Bellman deterministico nel **97,87%** e nel **97,27%** dei casi. Sono stime ottenute con regressione sulle indicatrici degli stati sotto la legge nota. Il riferimento ha azioni certificate e un errore massimo inferiore a 5 wei sulle attese usate nel confronto. La simulazione dimostra che i due metodi recuperano la soluzione della ricorsione con dati sufficienti. Per quel processo il solver deterministico dispone già della legge corretta. [Disegno, tre seed, errori standard e bias-varianza](verifica_numerica_continuazione.md)

## Risultati di sviluppo e freeze

Tutte le 20 configurazioni hanno completato il replay di validation sulle stesse 150.405 origini. Il costo KAIROS in validation è **271,705076 Mwei/gas**. I costi dei due kernel congelati sono **271,704981** per il 32×4 e **271,699441** per il 64×4. La migliore nuova specifica costa **271,790861**. Sullo stesso campione di selezione il delta contro KAIROS è +85.785 wei/gas, IC 95% giornaliero [−34.488, +192.731]. Il vincitore è stato congelato prima del replay storico con SHA-256 `dceb488bc6ed61826255bd39f500bc882a2b6ed99ed79a091b318474264d67fa`. [Ranking completo](../../outputs/control_exp/continuation_bellman/ranking.csv) · [Freeze](../../outputs/control_exp/continuation_bellman/freeze.json)

| Configurazione | Costo validation Mwei/gas | Δ vs KAIROS (wei/gas) | Rango interno 1 / 2 / 3¹ |
|---|---:|---:|---:|
| `mlp_fvi_ratio_enriched` | 271,790861 | +85.785 | 2 / 5 / 3 |
| `mlp_aux_fvi_ratio_enriched` | 271,825918 | +120.841 | 1 / 2 / 1 |
| `mlp_lsmc_ratio_enriched` | 271,848797 | +143.720 | 4 / 1 / 4 |
| `boost_fvi_ratio_prototype` | 271,872204 | +167.128 | 3 / 3 / 5 |
| `ridge_fvi_ratio_prototype` | 272,063886 | +358.809 | 7 / 4 / 8 |
| `boost_lsmc_ratio_prototype` | 272,347900 | +642.824 | 5 / 6 / 2 |
| `boost_lsmc_ratio_enriched` | 272,455416 | +750.339 | 6 / 7 / 7 |
| `boost_fvi_ratio_enriched` | 272,618894 | +913.817 | 8 / 8 / 6 |
| `boost_fvi_ratio_signals` | 272,924824 | +1.219.748 | 9 / 9 / 9 |
| `ridge_lsmc_ratio_enriched_simple` | 273,092561 | +1.387.485 | Controllo in-sample |
| `ridge_fvi_ratio_enriched_simple` | 273,097201 | +1.392.125 | Controllo in-sample |
| `ridge_lsmc_ratio_enriched` | 273,240409 | +1.535.333 | 10 / 10 / 10 |
| `ridge_fvi_ratio_enriched` | 273,405221 | +1.700.145 | 11 / 12 / 11 |
| `ridge_fvi_ratio_history` | 273,568864 | +1.863.787 | 12 / 13 / 13 |
| `ridge_fvi_ratio_signals` | 274,032748 | +2.327.672 | 13 / 11 / 12 |
| `ridge_fvi_ratio_enriched_price` | 274,467447 | +2.762.370 | 15 / 14 / 15 |
| `ridge_fvi_ratio_minimal` | 274,603086 | +2.898.010 | 17 / 17 / 14 |
| `ridge_fvi_gap_enriched` | 274,898545 | +3.193.468 | 14 / 15 / 16 |
| `ridge_fvi_absolute_enriched` | 274,953209 | +3.248.133 | 16 / 16 / 17 |
| `ridge_fvi_ratio_enriched_price2` | 276,649170 | +4.944.093 | 18 / 18 / 18 |

¹ Rango fra i 18 eleggibili, calcolato sul costo medio di ciascun segmento, in ordine cronologico. I tre segmenti contengono 295.516, 200.951 e 212.772 origini. Il minimo interno si alterna fra MLP ausiliaria, MLP LSMC e MLP ausiliaria. La MLP FVI scelta arriva seconda, quinta e terza. Il segnale che le reti migliorano la ridge si ripete; l’ordine fra le reti varia nel tempo. Lo storico valuta soltanto il modello fissato dalla regola preregistrata. [Costi, audit dei prefissi e offset per configurazione](../../outputs/control_exp/continuation_bellman/development/)

A regressore e trasformazione fissati, la ridge FVI guadagna circa **1,198 Mwei/gas** passando dallo stato minimo a quello arricchito e **2,539 Mwei/gas** adottando i segnali a prototipi rispetto al minimo. Una MLP FVI sullo stato arricchito costa **1,614 Mwei/gas** meno della ridge FVI sullo stesso stato. Con la stessa architettura il target FVI costa **57.935 wei/gas** meno del target LSMC; la testa ausiliaria aumenta il costo di **35.057 wei/gas**. Sullo stato arricchito il boosting, invece, beneficia del target LSMC. Questi ordini di validation dipendono dalla classe di regressori. La capacità e la rappresentazione recuperano una parte importante del divario con KAIROS, ma nessuna specifica preregistrata lo chiude in validation.

## Che cosa cambia pesando per il prezzo

Su validation, con le stesse 81 feature e FVI ridge, la seguente previsione ha un target comune osservabile per tutte le politiche. È il prezzo dell’ultima opportunità, previsto al quarto parent, anche per gli episodi che si sarebbero già fermati. L’ultima colonna misura invece l’effetto dell’intera politica a cinque opportunità.

| Target e peso | RMSE di Q₂ (Mwei/gas) | RMSE di Q₂ (pb del prezzo corrente) | Δ costo a cinque opportunità contro KAIROS (Mwei/gas) |
|---|---:|---:|---:|
| Costo assoluto | 32,254 | 578,33 | +3,248 |
| Differenza di costo | 32,254 | 578,05 | +3,193 |
| Rapporto, peso uniforme | 30,804 | 491,15 | +1,700 |
| Rapporto, peso prezzo | 30,118 | 490,46 | +2,762 |
| Rapporto, peso prezzo² | 30,214 | 501,63 | +4,944 |

Le 1.043 osservazioni sopra il 99° percentile del prezzo al quarto parent rappresentano circa lo 0,69% delle origini e spiegano il 63–65% della somma degli errori quadrati assoluti di questi cinque modelli. Il bias di \(\widehat Q_5\) contro il costo di continuazione realizzato dalla propria politica passa da −2,460 Mwei con peso uniforme a −5,186 con peso prezzo e −52,840 con peso prezzo². Nei modelli pesati la previsione di un singolo prezzo può migliorare mentre le scelte successive costano di più. Il risultato riguarda questa famiglia di regressori e la sua sensibilità alla coda dei prezzi. [Errore a un passo per fascia](../../outputs/control_exp/continuation_bellman/ablation_q2_validation.csv) · [Calibrazione alla radice e costi](../../outputs/control_exp/continuation_bellman/ablation_q5_validation.csv)

### Quanto conta il cross-fitting

A supporto identico per ciascuna testa, il controllo FVI con target in-sample costa **308.020 wei/gas in meno** della corrispondente ridge fuori campione in validation. Il bias di \(\widehat Q_5\) rispetto alla continuazione realizzata cambia da −2,460 a +0,726 Mwei. Per LSMC il controllo semplice costa **147.848 wei/gas in meno**, con bias da +1,254 a +0,831 Mwei. Le due regressioni di \(Q_2\) sono identiche entro ciascuna coppia poiché al primo passo il target è direttamente osservato. Questi dati non sostengono un ottimismo sistematico del fit semplice in validation. Il contrasto comprende sia il riuso dei dati sia la minore dimensione e la diversa epoca dei modelli inferiori nei prefissi OOF. I controlli semplici rimangono esclusi dalla scelta come preregistrato. [Differenze appaiate semplice meno fuori campione](../../outputs/control_exp/continuation_bellman/ablation_simple_oof_validation.csv)


## Confronto delle quattro politiche sullo storico

Le 321.066 azioni per politica coprono 45 giorni UTC, dall’8 giugno al 22 luglio 2026. Un Mwei equivale a un milione di wei. Il risparmio medio sull’invio immediato è la media dei rapporti per origine; il +0,05758% citato in apertura è invece il sovraccosto della regressione diviso per il costo medio KAIROS. Il regret monetario è il costo scelto meno il minimo realizzato delle cinque fee, mediato sulle origini. Il minimo è disponibile solo per la valutazione ex post.

| Politica | Costo medio Mwei/gas | Risparmio medio sull’invio immediato | Primo minimo | Regret medio Mwei/gas |
|---|---:|---:|---:|---:|
| KAIROS rolling | 175,830759 | 2,0979% | 42,471% | 5,547737 |
| Bellman sequenziale 32×4 | 175,846203 | 2,0999% | 43,624% | 5,563181 |
| Bellman raffinato 64×4 | 175,845998 | 2,0971% | 43,601% | 5,562976 |
| Bellman con regressione | 175,932002 | 2,0458% | 43,260% | 5,648980 |

| Politica | Blocco 1 | Blocco 2 | Blocco 3 | Blocco 4 | Blocco 5 |
|---|---:|---:|---:|---:|---:|
| KAIROS rolling | 22,812% | 16,468% | 15,191% | 15,359% | 30,170% |
| Bellman sequenziale 32×4 | 20,542% | 15,451% | 13,941% | 14,152% | 35,915% |
| Bellman raffinato 64×4 | 20,331% | 15,182% | 14,207% | 14,170% | 36,110% |
| Bellman con regressione | 19,653% | 15,250% | 13,655% | 15,014% | 36,429% |

La rete sceglie il quinto blocco nel 36,429% degli episodi, contro il 30,170% di KAIROS. La sua accuracy cresce di **0,789 punti percentuali** rispetto a KAIROS, IC 95% giornaliero [+0,330, +1,277] punti. I due Bellman a kernel raggiungono sia un costo inferiore sia più primi minimi della regressione in questa finestra. [Livelli e frequenze](../../outputs/control_exp/continuation_bellman/scores_testing.csv)

| Regressione meno riferimento | Δ medio wei/gas | IC 95% giorni | IC 95% blocchi di tre giorni |
|---|---:|---:|---:|
| KAIROS rolling | +101.243 | [+29.575; +174.884] | [+18.177; +197.497] |
| Bellman sequenziale 32×4 | +85.799 | [+55.077; +116.601] | [+50.228; +124.594] |
| Bellman raffinato 64×4 | +86.004 | [+52.691; +119.182] | [+50.431; +126.614] |

I 5.000 ricampionamenti con seed 2026 mantengono le politiche accoppiate e dividono il totale in wei per il numero di origini estratte. La rete risulta meno cara di KAIROS in **13 giorni su 45**. Eliminando un giorno alla volta il delta rimane positivo, tra **+83.661 e +113.309 wei/gas**. I risultati resistono a entrambe le unità di ricampionamento, pur restando condizionati all’unica finestra storica del progetto. [Sensibilità ai giorni](../../outputs/control_exp/continuation_bellman/daily_influence_testing.csv) · [Tutti gli IC e le metriche secondarie](../../outputs/control_exp/continuation_bellman/paired_testing.csv)

![Differenza appaiata di costo rispetto a KAIROS, con IC bootstrap al 95%](../../outputs/control_exp/continuation_bellman/figures/confronto_costi.png)

### Da dove vengono i 101.243 wei/gas

| Esito per la regressione contro KAIROS | Origini | Quota | Δ medio nel gruppo (wei/gas) | Contributo al Δ totale (wei/gas) |
|---|---:|---:|---:|---:|
| Costo inferiore | 48.661 | 15,16% | −8.104.570 | −1.228.335 |
| Stesso costo | 227.007 | 70,70% | +0 | +0 |
| Costo superiore | 45.398 | 14,14% | +9.403.106 | +1.329.578 |

La regressione costa meno in **3.263 episodi in più** rispetto a quelli in cui costa di più. Tuttavia il guadagno medio per caso favorevole è 8,105 Mwei e la perdita media per caso sfavorevole è 9,403 Mwei. La differenza fra i contributi pesati spiega interamente il risultato. Una metrica che contasse soltanto le decisioni migliori avrebbe indicato la direzione opposta. [Decomposizione su tutte le origini](../../outputs/control_exp/continuation_bellman/decomposition_testing.csv)

| Quartile del prezzo iniziale | Origini | Δ medio contro KAIROS (wei/gas) | Contributo al totale (wei/gas) |
|---|---:|---:|---:|
| 1 | 5.828 | −196.668 | −3.570 |
| 2 | 97.823 | −11.477 | −3.497 |
| 3 | 147.107 | +153.337 | +70.257 |
| 4 | 70.308 | +173.772 | +38.053 |

I confini sono 40.966.708, 88.980.431 e 189.159.886 wei/gas, stimati sul **training**. Le frequenze storiche sono quindi diverse da un quarto. Il terzo quartile contribuisce +70.257 wei/gas al delta, il quarto +38.053. La coda estrema ha segno opposto: sopra il 99° percentile del training, 453 origini su sei giorni, il candidato costa in media **7,601 Mwei/gas meno** di KAIROS, con un contributo di −10.724 wei/gas sul totale. Il deterioramento storico è più ampio della sola coda estrema. [Scomposizione per prezzo](../../outputs/control_exp/continuation_bellman/price_testing.csv) · [Coda del prezzo](../../outputs/control_exp/continuation_bellman/price_tail_testing.csv)

## Accuratezza della continuazione e soglia decisionale

Con due opportunità la decisione di attendere conduce obbligatoriamente al prezzo del blocco successivo. Sulla validation possiamo quindi usare lo **stesso target osservabile** per i due kernel e la MLP. Tutti arrivano forzatamente al quarto parent e i kernel conservano il quartile di prezzo dell’origine. Nell’ultima colonna un valore negativo favorisce la MLP sull’errore di previsione.

| Modello | Bias Mwei/gas | RMSE Mwei/gas | RMSE in punti base | IC 95% Δ RMSE della regressione (wei/gas) |
|---|---:|---:|---:|---:|
| Bellman con regressione | +0,2801 | 29,9071 | 474,09 | — |
| Bellman sequenziale 32×4 | −0,0190 | 29,9541 | 474,26 | [−154.728; +13.257] |
| Bellman raffinato 64×4 | −0,0223 | 29,9010 | 473,99 | [−102.570; +65.781] |

La MLP riduce l’RMSE a un passo di 47.006 wei/gas rispetto al 32×4 e lo aumenta di 6.029 rispetto al 64×4. Entrambi gli intervalli includono zero. Per questa previsione osservabile i dati non stabiliscono un vantaggio della regressione sui kernel. Per gli orizzonti superiori il vero valore ottimo condizionato del mercato resta ignoto. Il confronto della continuazione prevista con un rollout congelato misura congiuntamente calibrazione e variabilità dei prezzi effettivi. [Target comune e IC per entrambe le unità temporali](../../outputs/control_exp/continuation_bellman/validation_q2_kernels.csv)

| Opportunità residue | Visite | Q̂ medio Mwei | Costo medio se si attende Mwei | Bias Mwei | RMSE Mwei |
|---|---:|---:|---:|---:|---:|
| 5 | 321.066 | 176,604 | 176,796 | −0,192 | 23,024 |
| 4 | 257.966 | 174,340 | 174,641 | −0,301 | 19,297 |
| 3 | 209.005 | 180,610 | 180,798 | −0,189 | 17,324 |
| 2 | 165.165 | 185,518 | 185,364 | +0,155 | 15,154 |

La tabella considera le visite effettive della politica sullo storico. Il bias è previsione meno costo osservato dopo una prima attesa seguita dalle scelte congelate. Alla radice il costo **previsto della scelta** è 175,835077 Mwei/gas e il realizzato è 175,932002, una sottostima di 96.925 wei/gas. È diverso dal bias della sola continuazione, −192.318 wei/gas. Prima delle decisioni il modello conosce la previsione; la traiettoria che permette di giudicarla si osserva dopo. [Calibrazione per orizzonte, prezzo e margine](../../outputs/control_exp/continuation_bellman/continuation_testing.csv)

Alla prima decisione, 9.307 origini (**2,90%**) si trovano a meno di 20 punti base dalla soglia. Il margine medio previsto “attendere meno inviare” è appena +4.062 wei/gas, quello realizzato sulla stessa popolazione è +695.243. Nel 49,21% di questi casi l’alternativa scelta costa più del controfattuale realizzato. Su tutte le origini, alla prima decisione, la perdita positiva ex post per attese costose vale in media 2,556 Mwei/gas per visita e quella per arresti costosi 0,708. Sono scarti su traiettorie rumorose; non si possono interpretare come errori certi della scelta condizionata né sommare tra orizzonti. [Margini, visite e scarti per fascia](../../outputs/control_exp/continuation_bellman/continuation_testing.csv)

**Conclusione per il progetto.** La regressione backward implementa correttamente il Bellman inattivo e converge verso il riferimento nella simulazione a legge nota. Sul mercato reale non emerge una previsione a un passo più precisa in modo convincente rispetto ai due kernel. Le differenze di calibrazione e di arresto si traducono in perdite più grandi nei casi economici sfavorevoli. Per questa batteria, la risposta alla domanda sul costo medio è negativa: il candidato scelto è più caro di tutti e tre i riferimenti sullo storico. Il risultato non identifica un limite generale di FVI o LSMC. Feature, classe di funzione, quantità di dati effettivi nelle code e distribuzioni nei diversi periodi cambiano l’approssimazione ottenuta; la legge reale non è osservabile interamente.

## Riproduzione e verifica indipendente

Il refit indipendente del vincitore sul training completo ha riprodotto tutti i **601.620 valori di continuazione** e tutti i **150.405 offset** della validation. La differenza massima osservata è zero wei/gas, anche prima della tolleranza numerica, e coincidono i tre costi dei segmenti interni. I 26 fit di prefisso e finali ricevono le stesse etichette con o senza la funzione che calcola gli score interni. [Ricevuta del refit](../../outputs/control_exp/continuation_bellman/validation_refit.json)

La suite del progetto ha superato **309 test** nella venv. I due test che richiedono scikit-learn, saltati in quella venv, hanno superato anche l’esecuzione separata nell’ambiente Finance. I **22 test specifici** del nuovo studio passano, compresi casi enumerabili, rapporto fra prezzi adiacenti, parità, deadline, perturbazione degli header futuri e bootstrap. Ruff e il controllo Vulture del repository al 90% hanno completato la verifica. Le 455 impronte del nuovo freeze sono state ricontrollate dopo il replay. Il lavoro è locale su `math-dev`, senza commit o push. [Suite completa](../../outputs/control_exp/continuation_bellman/logs/tests_full.log) · [Test specifici](../../outputs/control_exp/continuation_bellman/logs/tests_continuation.log) · [Test in Finance](../../outputs/control_exp/continuation_bellman/logs/tests_sklearn.log)

Il notebook rilegge i risultati, ricalcola il costo dalle azioni per origine e verifica le impronte del freeze e del replay. La directory del nuovo esperimento contiene le quattro teste di ciascuna configurazione, gli offset di validation, le soglie calcolate sul training, i dati di audit dei fold e le decisioni per origine con le quattro continuazioni del vincitore. I log separano ridge, boosting, MLP e modelli con i segnali a prototipi. Le regressioni hanno utilizzato tutte le righe ammissibili per ciascuna testa. Il runtime PyTorch 2.7.1 del progetto esponeva la CPU Apple Silicon e dichiarava MPS non disponibile. Il boosting ha utilizzato scikit-learn 1.7.1 nell’ambiente Finance, esportando gli alberi e verificando la predizione dell’implementazione portabile contro il regressore originale. [Notebook eseguito](../../experiments/math_exp/control_exp/continuation_bellman/continuation.ipynb) · [Manifesto dei modelli e del codice](../../outputs/control_exp/continuation_bellman/freeze.json) · [Ricevuta dello storico](../../outputs/control_exp/continuation_bellman/replay.json)

Per verificare la copia consegnata dalla radice del progetto si può eseguire il primo gruppo di comandi. Il secondo gruppo ripete l’addestramento in una **copia separata** con gli output precedenti, il Corpus, la venv e una nuova directory di output per `continuation_bellman`.

```bash
export PYTHONPATH=.:src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export KAIROS_SKLEARN_PYTHON=/opt/anaconda3/envs/Finance/bin/python
m=experiments.math_exp.control_exp.continuation_bellman
.venv/bin/python -m "$m.study" verify
.venv/bin/python -m "$m.study" evaluate
.venv/bin/python -m pytest -q tests/test_continuation*.py
```

```bash
.venv/bin/python -m "$m.study" register
.venv/bin/python -m "$m.study" train
.venv/bin/python -m "$m.numerics"
.venv/bin/python -m "$m.ablation"
.venv/bin/python -m "$m.study" freeze
.venv/bin/python -m "$m.refit_check" --blas-threads 1
.venv/bin/python -m "$m.study" evaluate
```

Il **1° gennaio–14 febbraio 2027 UTC** è riservato alla conferma indipendente. Il nuovo protocollo abbina sullo stesso Corpus il vincitore di questo studio, i due Bellman sequenziali e il precedente Bellman a quattro fasce al medesimo KAIROS. Per ciascuno dei quattro contrasti usa un IC bootstrap bilaterale al **98,75%** con correzione di Bonferroni. Un estremo superiore strettamente negativo supporta superiorità nella famiglia preregistrata. Servono tutti i 45 giorni finalizzati, la storia iniziale e le cinque fee finali. Le finestre mempool del 23–31 luglio e del 1–14 agosto 2026 restano riservate. [Protocollo e criterio simultaneo](protocollo_regressione_continuazione.md) · [Driver per il Corpus prospettico](../../experiments/math_exp/control_exp/continuation_bellman/prospective.py)
